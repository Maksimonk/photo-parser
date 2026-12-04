"""Конвейер анализа: синхронизация с коллектором, этапы по заданиям, сводка.

Порядок: sync → prefilter → detect → quality → embed → cluster → best.
Каждый этап (кроме best) берёт задания из ``analysis_jobs``; запись строк
этапа для одной картинки, постановка задания следующего этапа и отметка done
идут ОДНОЙ транзакцией. Поэтому процесс можно убить в любой момент
(в том числе SIGKILL) и запустить той же командой: незавершённое повторится,
завершённое не повторится, полузаписанных лиц не бывает.

Повторный запуск без новых данных ничего не меняет (идемпотентность):
sync ставит задания через ``ON CONFLICT DO NOTHING``, этапы трогают только
свои незавершённые задания, best пишет только изменившиеся строки.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

import cv2
import numpy as np

from .. import config as base_config
from ..activity import log as activity_log
from ..analysis_db import initialize_analysis_database
from ..db.connection import Database
from ..errors import report
from . import cluster as clustering
from . import video_tracks
from . import models
from .config import AnalysisConfig, load_config, lock_path
from . import alpha, face_height
from .decode import Decoded, DecodeError, MissingFileError, decode, dhash_image, read_bytes, to_bgr
from .dedup import NearDupIndex, decide
from .detectors import Detection, FaceDetector, create_detector, detect_scaled, landmarks_from_list
from .embedders import FaceEmbedder, create_embedder, from_blob, to_blob
from . import identity, isolate, multimodel
from .zoo.base import FaceContext
from .jobs import (
    STAGE_VIDEO,
    STAGE_ATTRIBUTES,
    STAGE_POSE,
    SKIP_DUPLICATE,
    SKIP_NO_MODEL,
    STAGE_CLUSTER,
    STAGE_DETECT,
    STAGE_EMBED,
    STAGE_PREFILTER,
    STAGE_QUALITY,
    Job,
    JobQueue,
    LeaseLostError,
)
from .lock import analysis_lock
from .quality import (
    REASON_BLURRY,
    REASON_SOURCE_DELETED,
    REASON_DUPLICATE,
    REASON_LOW_CONFIDENCE,
    REASON_LOW_QUALITY,
    REASON_MANUAL_REJECTED,
    REASON_NOT_LIVE,
    REASON_NOT_PHOTO,
    REASON_PASSPORT,
    REASON_NOT_FACE,
    NOT_REAL_FACES,
    REJECT_SEVERITY,
    assess_face,
    false_face_reason,
    looks_not_photo,
    most_severe,
    quality_reject_reason,
    size_reason,
    weighted_total,
    weights_json,
)
from .source import CollectorUnavailableError, iter_videos, iter_work_units, open_collector_readonly

STAGE_BEST = "best"
# причины, которые этап качества пересчитывает каждый раз (пороги и выбор моделей могли смениться)
RECOMPUTED_REASONS = frozenset({REASON_BLURRY, REASON_LOW_QUALITY, REASON_PASSPORT, REASON_NOT_LIVE, REASON_MANUAL_REJECTED})
ALL_STAGES = (STAGE_VIDEO, STAGE_PREFILTER, STAGE_DETECT, STAGE_POSE, STAGE_ATTRIBUTES, STAGE_QUALITY,
              STAGE_EMBED, STAGE_CLUSTER, STAGE_BEST)
FRAMES_DIRNAME = os.path.join("analysis", "video_frames")  # от корня датасета
SOURCE_VIDEO_FRAME = "video_frame"

# «тот же человек» по модели: средний косинус к лицам персоны (ниже — «другой»); пороги —
# по парам LFW (identity.py, configs/identity_thresholds.yaml), без файла — прежние значения
IDENTITY_MARGIN = 0.05

IMAGE_PENDING = "pending"
IMAGE_DONE = "done"
IMAGE_REJECTED = "rejected"

# причины отбраковки картинки целиком (analysis_images.reject_reason)
REASON_MISSING_FILE = "missing_file"
REASON_DECODE_ERROR = "decode_error"
REASON_IMAGE_TOO_SMALL = "too_small"
REASON_NO_FACE = "no_face"
# отказы, от которых картинка оживает сама, когда файл снова на месте
_REVIVABLE = ("missing_file", "source_deleted")


class DataDirMissing(RuntimeError):
    """Каталог датасета не найден: иначе весь датасет отбраковался бы как missing_file."""
# не прошли prefilter: в индекс почти-дубликатов не попадают
# такие картинки не могут быть каноном почти-дубликатов (файла нет / не читается / мелкая)
PREFILTER_REJECTS = (REASON_MISSING_FILE, REASON_DECODE_ERROR, REASON_IMAGE_TOO_SMALL,
                     REASON_DUPLICATE, REASON_SOURCE_DELETED)

_SYNC_CHUNK = 1000
# модель личности (ArcFace) не загрузилась: столько повторов с такой паузой, потом — ждать следующего прохода
IDENTITY_LOAD_RETRIES = 2
# белый фон в папках фото — не дольше стольких секунд за проход: остальное следующим (новые фото не ждут часами)
FOLDERS_BG_SECONDS = 300.0
IDENTITY_RETRY_PAUSE = 5.0


@dataclass
class StageStats:
    claimed: int = 0
    done: int = 0
    failed: int = 0
    skipped: int = 0
    lease_lost: int = 0
    rejected: Counter = field(default_factory=Counter)
    faces: Counter = field(default_factory=Counter)
    note: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "claimed": self.claimed,
            "done": self.done,
            "failed": self.failed,
            "skipped": self.skipped,
        }
        if self.lease_lost:
            data["lease_lost"] = self.lease_lost
        if self.rejected:
            data["rejected"] = dict(sorted(self.rejected.items()))
        if self.faces:
            data["faces"] = dict(sorted(self.faces.items()))
        if self.note:
            data["note"] = self.note
        return data


def _detection_from_row(row: Any) -> Detection:
    landmarks = None
    if row["landmarks_json"]:
        try:
            landmarks = landmarks_from_list(json.loads(row["landmarks_json"]))
        except (TypeError, ValueError):
            landmarks = None
    return Detection(
        x=float(row["x"]),
        y=float(row["y"]),
        w=float(row["w"]),
        h=float(row["h"]),
        score=float(row["det_score"] if row["det_score"] is not None else 0.0),
        landmarks=landmarks,
        face_height_px=_row_get(row, "face_height_px"),
        frame_height_px=_row_get(row, "frame_height_px"),
    )


def _frame_ms(capture: Any, index: int, fps: float) -> int:
    """Время кадра видео, мс: метка самого кадра (``CAP_PROP_POS_MSEC`` после ``grab``) — у видео с
    переменной частотой кадров номер / fps врёт (ревью 4.12 п. 10); метки нет — номер / fps."""
    try:
        pos = float(capture.get(cv2.CAP_PROP_POS_MSEC))
    except Exception:  # noqa: BLE001
        pos = 0.0
    if pos > 0:
        return int(round(pos))
    return int(round(index * 1000.0 / fps))


def _row_get(row: Any, key: str) -> Any:
    """Поле строки, если оно есть в выборке (старые запросы без новых колонок)."""
    try:
        value = row[key]
    except (IndexError, KeyError):
        return None
    return None if value is None else float(value)



def relevance_reason(cfg: AnalysisConfig, det: Detection, bgr: np.ndarray,
                     members: Optional[dict[str, Detection]] = None, detectors: int = 1) -> Optional[str]:
    """Фильтр «лицо по делу»: уверенность, размер относительно кадра, не рисунок, не лицо.

    ``members`` — рамки детекторов, нашедших лицо (консенсус), ``detectors`` — сколько
    детекторов работало: лицо одного из нескольких без уверенности — ``not_face``.
    Отдельная функция — её же зовёт запуск по одной функции (``features.detect``).
    """
    height, width = bgr.shape[:2]
    reasons = []
    if det.score < cfg.min_det_score:
        reasons.append(REASON_LOW_CONFIDENCE)
    reasons.append(size_reason(cfg, det, width, height))
    if looks_not_photo(bgr, det, cfg):
        reasons.append(REASON_NOT_PHOTO)
    reasons.append(false_face_reason(
        cfg, found=len(members) if members else None, detectors=detectors,
        best_score=max((d.score for d in members.values()), default=None) if members else None,
        landmarks=det.landmarks, box_w=det.w))
    return most_severe(*reasons)

class Pipeline:
    """Обработчики этапов поверх одной открытой analysis.sqlite."""

    def __init__(
        self,
        db: Database,
        cfg: AnalysisConfig,
        queue: JobQueue,
        *,
        data_dir: str,
        detector: Optional[FaceDetector] = None,
        embedder: Optional[FaceEmbedder] = None,
        detector_message: str = "",
        embedder_message: str = "",
        now: Callable[[], float] = time.time,
        log: Callable[[str], None] = print,
        detectors: Optional[Sequence[FaceDetector]] = None,
        embedders: Optional[Sequence[FaceEmbedder]] = None,
        attribute_models: Optional[dict[str, Any]] = None,
        rules: Optional[Any] = None,
        force_models: Optional[Iterable[str]] = None,
        pose_filter: Optional[Any] = None,
        height_meter: Optional[Any] = None,
        redetect: bool = False,
        identity_wait: str = "",
        gate: Optional[Callable[[], None]] = None,
    ):
        self.db = db
        self.cfg = cfg
        self.queue = queue
        self.data_dir = data_dir
        # несколько моделей на задачу; первая — основная (ею пишутся старые колонки)
        self.detectors = list(detectors) if detectors else ([detector] if detector else [])
        self.embedders = list(embedders) if embedders else ([embedder] if embedder else [])
        self.detector = self.detectors[0] if self.detectors else None
        self.embedder = self.embedders[0] if self.embedders else None
        self.attribute_models = dict(attribute_models or {})
        self.rules = rules
        # reanalyze --model: эти модели пересчитать, даже если ответы уже есть
        self.force_models = set(force_models or ())
        self.detector_message = detector_message
        self.embedder_message = embedder_message
        self.now = now
        self.log = log
        self._dup_index: Optional[NearDupIndex] = None
        self._person_index: Optional[clustering.PersonIndex] = None
        self._primary: Optional[str] = None
        self.pose_filter = pose_filter  # analysis/pose: None — создаётся по настройкам при первом лице
        # высота лица (D-078, face_height.Meter): None — высота по рамке, измерит следующий проход с весами
        self.height_meter = height_meter
        # analyze --redetect: этап поиска лиц ищет заново и там, где лица уже есть (F12, ``redetect.py``)
        self.redetect = redetect
        # модель личности профиля (ArcFace) не загрузилась: векторы и персоны ждут её (не подменяем SFace)
        self.identity_wait = identity_wait
        # режим idle (задача владельца 4.12): перед каждым снимком — подождать, пока идёт сбор (вне транзакции)
        self.gate = gate

    @property
    def primary(self) -> str:
        """Модель личности (D-064, D-067): её векторы в face_embeddings строят персоны и пары.
        Запоминается на этап (``run_stage`` сбрасывает): эмбеддер этапа embed пишет ту же."""
        if self._primary is None:
            preferred = self.embedder.name if self.embedder is not None else self.cfg.cluster_embedder
            self._primary = clustering.primary_model(self.db, preferred)
        return self._primary

    # --- синхронизация с коллектором ------------------------------------------------

    def sync(self, collector_path: str) -> dict[str, Any]:
        """Новые sha256 из коллектора → analysis_images + задания prefilter.

        Заодно: обновляет путь, если коллектор переложил те же байты (новая раскладка
        по содержимому), оживляет картинки, отбракованные как missing_file, когда файл
        вернулся, и выводит из персон лица картинок, исчезнувших из коллектора.
        """
        try:
            conn = open_collector_readonly(collector_path)
        except CollectorUnavailableError as exc:
            return {"error": str(exc)}
        units = added_images = added_jobs = revived = 0
        self.db.execute("CREATE TEMP TABLE IF NOT EXISTS sync_seen (sha256 TEXT PRIMARY KEY)")
        self.db.execute("DELETE FROM temp.sync_seen")
        complete = False
        try:
            chunk: list[Any] = []
            for unit in iter_work_units(conn):
                units += 1
                chunk.append(unit)
                if len(chunk) >= _SYNC_CHUNK:
                    a, j, r = self._sync_chunk(chunk)
                    added_images, added_jobs, revived = added_images + a, added_jobs + j, revived + r
                    chunk = []
            if chunk:
                a, j, r = self._sync_chunk(chunk)
                added_images, added_jobs, revived = added_images + a, added_jobs + j, revived + r
            videos = 0
            with self.db.transaction():
                for sha, video_id, path in iter_videos(conn):
                    self.db.execute(
                        "INSERT INTO analysis_videos (sha256, video_id, path) VALUES (?, ?, ?) "
                        "ON CONFLICT(sha256) DO UPDATE SET path = excluded.path",
                        (sha, video_id, path))
                    if self.queue.enqueue(sha, STAGE_VIDEO):
                        videos += 1
            complete = True
        finally:
            conn.close()
        deleted = self._sweep_deleted() if complete else 0
        return {"units": units, "new_images": added_images, "new_jobs": added_jobs,
                "revived": revived, "source_deleted": deleted, "new_videos": videos}

    def _sync_chunk(self, units: Sequence[Any]) -> tuple[int, int, int]:
        added_images = added_jobs = revived = 0
        with self.db.transaction():
            for unit in units:
                self.db.execute(
                    "INSERT OR IGNORE INTO temp.sync_seen (sha256) VALUES (?)", (unit.sha256,)
                )
                before = self._image_row(unit.sha256)
                # путь обновляем всегда: sha256 — личность картинки, место может смениться;
                # представитель image_id — только пока картинка не разобрана
                cursor = self.db.execute(
                    """
                    INSERT INTO analysis_images (sha256, image_id, path, width, height, status)
                    VALUES (?, ?, ?, ?, ?, 'pending')
                    ON CONFLICT(sha256) DO UPDATE SET
                        path = excluded.path,
                        image_id = CASE
                            WHEN analysis_images.decoded IS NULL
                                 AND analysis_images.status = 'pending'
                            THEN excluded.image_id ELSE analysis_images.image_id END
                    WHERE analysis_images.path IS NOT excluded.path
                       OR (analysis_images.decoded IS NULL
                           AND analysis_images.status = 'pending'
                           AND analysis_images.image_id IS NOT excluded.image_id)
                    """,
                    (unit.sha256, unit.image_id, unit.path, unit.width, unit.height),
                )
                if before is None:
                    added_images += cursor.rowcount or 0
                if self.queue.enqueue(unit.sha256, STAGE_PREFILTER):
                    added_jobs += 1
                if (
                    before is not None
                    and before["reject_reason"] in _REVIVABLE
                    and os.path.isfile(os.path.join(self.data_dir, unit.path))
                ):
                    self._revive(unit.sha256)
                    revived += 1
        return added_images, added_jobs, revived

    def _revive(self, sha256: str) -> None:
        """Файл снова на месте: картинка и её задания — заново в очередь (внутри транзакции)."""
        self.db.execute(
            "UPDATE analysis_images SET status = 'pending', reject_reason = NULL, decoded = NULL "
            "WHERE sha256 = ?",
            (sha256,),
        )
        self.db.execute(
            "UPDATE faces SET reject_reason = NULL WHERE sha256 = ? AND reject_reason = ?",
            (sha256, REASON_SOURCE_DELETED),
        )
        self.queue.reset_image(sha256)

    def _sweep_deleted(self) -> int:
        """Картинки, которых больше нет в коллекторе: лица выходят из персон.

        Ничего не удаляется: строки остаются с reject_reason='source_deleted';
        вернётся файл — ``_revive`` при следующей синхронизации.
        """
        rows = self.db.query_all(
            """
            SELECT sha256 FROM analysis_images
             WHERE (reject_reason IS NULL OR reject_reason NOT IN (?, 'merged'))  -- merged: склеен с лучшей (D-076)
               AND source_kind != 'video_frame'  -- кадров видео в коллекторе нет по построению
               AND sha256 NOT IN (SELECT sha256 FROM temp.sync_seen)
            """,
            (REASON_SOURCE_DELETED,),
        )
        if not rows:
            return 0
        now = self.now()
        for row in rows:
            sha = row["sha256"]
            with self.db.transaction():
                face_ids = [
                    int(r["face_id"])
                    for r in self.db.query_all("SELECT face_id FROM faces WHERE sha256 = ?", (sha,))
                ]
                if face_ids:
                    self.db.execute(
                        "UPDATE faces SET reject_reason = ? WHERE sha256 = ?",
                        (REASON_SOURCE_DELETED, sha),
                    )
                    clustering.detach_faces(self.db, face_ids, now, model=self.primary)
                self.db.execute(
                    "UPDATE analysis_images SET status = 'rejected', reject_reason = ?, "
                    "analyzed_at = ? WHERE sha256 = ?",
                    (REASON_SOURCE_DELETED, now, sha),
                )
                self.db.execute(
                    """
                    UPDATE analysis_jobs
                       SET status = 'skipped', last_error = ?, next_retry_at = NULL,
                           lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                     WHERE sha256 = ? AND status IN ('pending', 'failed', 'in_progress')
                    """,
                    (REASON_SOURCE_DELETED, now, sha),
                )
                self._promote_dependents(sha)
        with self.db.transaction():
            clustering.update_best_shots(self.db, now)
        return len(rows)

    def _promote_dependents(self, lost: str) -> Optional[str]:
        """Канон пропал/битый: крупнейший из его дубликатов становится каноном.

        Остальные дубликаты переезжают на него. Вызывается внутри транзакции.
        """
        heir = self.db.query_one(
            """
            SELECT sha256 FROM analysis_images
             WHERE near_dup_of = ?
             ORDER BY COALESCE(width, 0) * COALESCE(height, 0) DESC, sha256
             LIMIT 1
            """,
            (lost,),
        )
        if heir is None:
            return None
        new = heir["sha256"]
        self.db.execute(
            "UPDATE analysis_images SET near_dup_of = ? WHERE near_dup_of = ? AND sha256 != ?",
            (new, lost, new),
        )
        self.db.execute(
            "UPDATE analysis_images SET near_dup_of = NULL, status = 'pending', "
            "reject_reason = NULL WHERE sha256 = ?",
            (new,),
        )
        self.db.execute(
            "UPDATE faces SET reject_reason = NULL WHERE sha256 = ? AND reject_reason = ?",
            (new, REASON_DUPLICATE),
        )
        self.queue.reset_image(new)
        return new

    # --- общий цикл этапа ------------------------------------------------------------

    def run_stage(self, stage: str, limit: Optional[int] = None) -> StageStats:
        handlers: dict[str, Callable[[Job, StageStats], None]] = {
            STAGE_VIDEO: self._video,
            STAGE_PREFILTER: self._prefilter,
            STAGE_DETECT: self._detect,
            STAGE_POSE: self._pose,
            STAGE_ATTRIBUTES: self._attributes,
            STAGE_QUALITY: self._quality,
            STAGE_EMBED: self._embed,
            STAGE_CLUSTER: self._cluster,
        }
        handler = handlers[stage]
        stats = StageStats()
        if stage in (STAGE_DETECT, STAGE_VIDEO) and self.detector is None:
            # задания остаются pending: появится модель — продолжим с того же места
            stats.note = self.detector_message or "детектор недоступен"
            return stats
        if stage in (STAGE_EMBED, STAGE_CLUSTER) and self.identity_wait:
            # задания остаются pending: модель личности загрузится — продолжим с того же места
            stats.note = self.identity_wait
            return stats
        if stage == STAGE_EMBED and self.embedder is not None:
            requeued = self.queue.requeue_skipped(STAGE_EMBED)
            if requeued:
                stats.note = f"возвращено в очередь после появления модели: {requeued}"
        if stage == STAGE_PREFILTER:
            self._dup_index = self._load_dup_index()
        self._primary = None
        if stage == STAGE_CLUSTER:
            self._person_index = clustering.PersonIndex.load(self.db, model=self.primary)
        processed = 0
        batch = max(1, int(self.cfg.batch_size))
        while limit is None or processed < limit:
            want = batch if limit is None else min(batch, limit - processed)
            jobs = self.queue.claim(stage, want)
            if not jobs:
                break
            for job in jobs:
                stats.claimed += 1
                if self.gate is not None:
                    self.gate()  # начался сбор — пауза после текущего снимка, база не занята
                try:
                    # попытка засчитывается только начатому заданию, не всей пачке
                    job = self.queue.start(job)
                    handler(job, stats)
                except LeaseLostError as exc:
                    stats.lease_lost += 1
                    self.log(f"[!] analysis_lease: {exc}")
                except Exception as exc:  # noqa: BLE001 — одно задание не валит прогон
                    stats.failed += 1
                    error = f"{type(exc).__name__}: {exc}"
                    retry_at = self.queue.fail(job, error)
                    tail = "без повтора (попытки исчерпаны)" if retry_at is None else "повтор позже"
                    where = f"{stage} {job.sha256[:16]}"
                    # в errors.log — всегда; в терминал — через log: при --json это
                    # stderr, и stdout остаётся чистым JSON
                    report("analysis_job", where, f"{error}; {tail}", quiet=True)
                    self.log(f"[!] analysis_job: {where}: {error}; {tail}")
            processed += len(jobs)
        return stats

    # --- вспомогательное ---------------------------------------------------------------

    def _image_row(self, sha256: str) -> Any:
        return self.db.query_one("SELECT * FROM analysis_images WHERE sha256 = ?", (sha256,))

    def _abs_path(self, row: Any) -> str:
        return os.path.join(self.data_dir, row["path"] or "")

    def _complete(self, job: Job) -> None:
        with self.db.transaction():
            self.queue.complete(job)

    def _reject_image(
        self, job: Job, reason: str, stats: StageStats, **fields: Any
    ) -> None:
        """Картинка отбракована целиком — строка остаётся, задание done."""
        values = {"status": IMAGE_REJECTED, "reject_reason": reason, "analyzed_at": self.now()}
        values.update(fields)
        assignments = ", ".join(f"{key} = ?" for key in values)
        with self.db.transaction():
            self.db.execute(
                f"UPDATE analysis_images SET {assignments} WHERE sha256 = ?",
                [*values.values(), job.sha256],
            )
            if reason in (REASON_MISSING_FILE, REASON_DECODE_ERROR):
                self._promote_dependents(job.sha256)
            self.queue.complete(job)
        stats.done += 1
        stats.rejected[reason] += 1

    def _decode(self, job: Job, row: Any, stats: StageStats) -> Optional[Decoded]:
        """Декодировать картинку этапа; сбой файла — отбраковка и None."""
        try:
            return decode(read_bytes(self._abs_path(row)))
        except MissingFileError:
            self._reject_image(job, REASON_MISSING_FILE, stats)
        except DecodeError:
            self._reject_image(job, REASON_DECODE_ERROR, stats, decoded=0)
        return None

    def _load_image(self, job: Job, row: Any, stats: StageStats):
        decoded = self._decode(job, row, stats)
        return decoded.rgb if decoded is not None else None

    # --- prefilter ------------------------------------------------------------------

    def _load_dup_index(self) -> NearDupIndex:
        index = NearDupIndex(self.cfg.phash_threshold)
        if not index.enabled:
            return index
        marks = ", ".join("?" for _ in PREFILTER_REJECTS)
        rows = self.db.query_all(
            f"""
            SELECT sha256, phash, width, height FROM analysis_images
             WHERE phash IS NOT NULL AND decoded = 1 AND near_dup_of IS NULL
               AND (reject_reason IS NULL OR reject_reason NOT IN ({marks}))
            """,
            PREFILTER_REJECTS,
        )
        for row in rows:
            index.add(row["sha256"], row["phash"], int(row["width"] or 0) * int(row["height"] or 0))
        return index

    def _prefilter(self, job: Job, stats: StageStats) -> None:
        row = self._image_row(job.sha256)
        if row is None:
            self._complete(job)
            stats.done += 1
            return
        decoded = self._decode(job, row, stats)
        if decoded is None:
            return
        image = decoded.rgb
        width, height = image.size
        # прозрачность (фон удалён): доля и заливка, на которой идёт анализ
        alpha_cols = {"alpha_share": round(decoded.alpha_share, 4), "alpha_fill": decoded.fill_tag}
        if min(width, height) < self.cfg.min_side:
            self._reject_image(
                job, REASON_IMAGE_TOO_SMALL, stats, width=width, height=height, decoded=1, **alpha_cols
            )
            return
        phash = dhash_image(image)
        area = width * height
        # кадры видео не склеиваются как почти-дубли: соседние кадры похожи, а лучший
        # (глаза открыты, анфас) выбирается среди лиц человека в группе дублей
        is_frame = row["source_kind"] == SOURCE_VIDEO_FRAME
        index = None if is_frame else self._dup_index
        matches = index.query(phash, exclude=job.sha256) if index is not None and phash else []
        if matches:
            # dHash серый и грубый (разные флаги с одинаковой яркостью — расстояние 0): совпадение —
            # только если и по пикселям тот же снимок (D-076, photo_dups.compare)
            from . import photo_dups

            matches = photo_dups.verified_matches(self.db, job.sha256, image, matches, data_dir=self.data_dir,
                                                  area=area, now=self.now)
        decision = decide(job.sha256, area, matches)
        now = self.now()
        with self.db.transaction():
            if decision.canonical:
                self.db.execute(
                    """
                    UPDATE analysis_images
                       SET width = ?, height = ?, decoded = 1, phash = ?, near_dup_of = ?,
                           status = 'rejected', reject_reason = ?, analyzed_at = ?,
                           alpha_share = ?, alpha_fill = ?
                     WHERE sha256 = ?
                    """,
                    (width, height, phash, decision.canonical, REASON_DUPLICATE, now,
                     alpha_cols["alpha_share"], alpha_cols["alpha_fill"], job.sha256),
                )
            else:
                self.db.execute(
                    """
                    UPDATE analysis_images
                       SET width = ?, height = ?, decoded = 1, phash = ?, near_dup_of = NULL,
                           status = 'pending', reject_reason = NULL, alpha_share = ?, alpha_fill = ?
                     WHERE sha256 = ?
                    """,
                    (width, height, phash, alpha_cols["alpha_share"], alpha_cols["alpha_fill"], job.sha256),
                )
                for old_key in decision.demote:
                    self._demote(old_key, job.sha256, now)
                self.queue.enqueue(job.sha256, STAGE_DETECT)
            self.queue.complete(job)
        stats.done += 1
        if decision.canonical:
            stats.rejected[REASON_DUPLICATE] += 1
            return
        if index is not None and phash:
            index.add(job.sha256, phash, area)
        for old_key in decision.demote:
            stats.rejected[REASON_DUPLICATE] += 1
            if index is not None:
                index.remove(old_key)

    def _demote(self, old: str, new: str, now: float) -> None:
        """Бывший канон стал дубликатом новой (более крупной) картинки.

        Его дубликаты переезжают на новый канон, незавершённые задания
        последующих этапов — в skipped, лица помечаются duplicate и выходят из
        персон. Ничего не удаляется: строки faces/face_quality остаются.
        """
        self.db.execute(
            "UPDATE analysis_images SET near_dup_of = ? WHERE near_dup_of = ?", (new, old)
        )
        self.db.execute(
            "UPDATE analysis_images SET near_dup_of = ?, status = 'rejected', "
            "reject_reason = ?, analyzed_at = ? WHERE sha256 = ?",
            (new, REASON_DUPLICATE, now, old),
        )
        self.db.execute(
            """
            UPDATE analysis_jobs
               SET status = 'skipped', last_error = ?, next_retry_at = NULL,
                   lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
             WHERE sha256 = ? AND stage != ? AND status IN ('pending', 'failed')
            """,
            (f"{SKIP_DUPLICATE} {new}", now, old, STAGE_PREFILTER),
        )
        face_ids = [
            int(r["face_id"])
            for r in self.db.query_all("SELECT face_id FROM faces WHERE sha256 = ?", (old,))
        ]
        if face_ids:
            self.db.execute(
                "UPDATE faces SET reject_reason = ? WHERE sha256 = ?", (REASON_DUPLICATE, old)
            )
            clustering.detach_faces(self.db, face_ids, now, model=self.primary)

    # --- detect ----------------------------------------------------------------------

    def _measure_heights(self, bgr: np.ndarray, detections: list[Detection]
                         ) -> list[tuple[Optional[float], Optional[str]]]:
        """Высота лица (D-078) — до отбора по размеру: рамкам ставится ``face_height_px``."""
        heights = face_height.measure_all(self.height_meter, bgr, [(d.x, d.y, d.w, d.h) for d in detections])
        for det, (height, _src) in zip(detections, heights, strict=True):
            det.face_height_px = height
        return heights

    def _frame_height(self, det: Detection, members: Optional[dict[str, Detection]] = None) -> float:
        """Высота кадра кропа (D-084) — до отбора по размеру: по рамкам всех детекторов, как в папке лиц."""
        from .folders import frame_height

        boxes = [(name, m.x, m.y, m.w, m.h) for name, m in (members or {}).items()]
        return round(frame_height({"x": det.x, "y": det.y, "w": det.w, "h": det.h, "boxes": boxes}, self.cfg), 1)

    def _relevance_reason(self, det: Detection, bgr: np.ndarray,
                          members: Optional[dict[str, Detection]] = None,
                          detectors: int = 1) -> Optional[str]:
        return relevance_reason(self.cfg, det, bgr, members, detectors)

    def _detect(self, job: Job, stats: StageStats) -> None:
        assert self.detector is not None
        row = self._image_row(job.sha256)
        # --redetect (F12): «лиц нет» — перепроверить текущими детекторами
        recheck = self.redetect and row is not None and row["reject_reason"] == REASON_NO_FACE
        if row is None or (row["status"] == IMAGE_REJECTED and not recheck):
            self._complete(job)
            stats.done += 1
            return
        existing = self.db.query_one(
            "SELECT COUNT(*) AS n FROM faces WHERE sha256 = ?", (job.sha256,)
        )
        if existing and int(existing["n"]) and not self.redetect:
            # лица уже записаны — не дублируем (повторный поиск — только командой ``analyze --redetect``).
            # Сюда приходит повторный prefilter (файл вернулся, копия стала каноном, перепроверка дублей):
            # он поставил снимку pending — снимок закрыть, иначе он навсегда «ждёт анализа»
            now = self.now()
            with self.db.transaction():
                self.db.execute(
                    "UPDATE analysis_images SET status = ?, reject_reason = NULL, face_count = ?, "
                    "analyzed_at = COALESCE(analyzed_at, ?) WHERE sha256 = ? AND status = ?",
                    (IMAGE_DONE, int(existing["n"]), now, job.sha256, IMAGE_PENDING))
                self.queue.enqueue(job.sha256, STAGE_POSE)
                self.queue.enqueue(job.sha256, STAGE_ATTRIBUTES)
                self.queue.complete(job)
            stats.done += 1
            return
        image = self._load_image(job, row, stats)
        if image is None:
            return
        bgr = to_bgr(image)
        per_model: dict[str, tuple[str, list[Detection]]] = {}
        for det_model in self.detectors:
            try:
                found = detect_scaled(det_model, bgr, self.cfg.detect_max_side)
            except Exception as exc:  # noqa: BLE001 — один детектор не роняет картинку
                if det_model is self.detector:
                    raise
                self.log(f"[!] детектор {det_model.name}: {type(exc).__name__}: {exc}")
                continue
            per_model[det_model.name] = (det_model.version, found)
        if len(per_model) > 1:
            consensus = multimodel.consensus({m: d for m, (_, d) in per_model.items()},
                                             image_size=(bgr.shape[1], bgr.shape[0]))
            detections = [c.detection for c in consensus]
            heights = self._measure_heights(bgr, detections)
            for c in consensus:
                c.detection.frame_height_px = self._frame_height(c.detection, c.members)
            det_name = "consensus"
            det_version = "+".join(per_model)
            faces = [(c.detection, self._relevance_reason(c.detection, bgr, c.members, len(per_model)))
                     for c in consensus]
            # «разное число лиц» — только по лицам, прошедшим фильтры детекции
            multimodel.place_count_mismatch(consensus, list(per_model), float(bgr.shape[0]),
                                            [reason is None for _, reason in faces])
        else:
            consensus = None
            detections = per_model[self.detector.name][1] if self.detector.name in per_model else []
            detections.sort(key=lambda d: (-d.score, d.x, d.y))
            heights = self._measure_heights(bgr, detections)
            for det in detections:
                det.frame_height_px = self._frame_height(det)
            det_name, det_version = self.detector.name, self.detector.version
            faces = [(det, self._relevance_reason(det, bgr)) for det in detections]
        now = self.now()
        if self.redetect and existing and int(existing["n"]):
            self._merge_redetected(job, row, faces, heights, consensus, per_model, det_name, det_version, now,
                                   stats)
            return
        face_ids: list[int] = []
        with self.db.transaction():
            for (det, reason), (height, height_src) in zip(faces, heights, strict=True):
                cursor = self.db.execute(
                    """
                    INSERT INTO faces (sha256, image_id, x, y, w, h, landmarks_json, det_score,
                                       detector, detector_version, reject_reason, created_at,
                                       face_height_px, face_height_src, frame_height_px)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job.sha256,
                        row["image_id"],
                        det.x,
                        det.y,
                        det.w,
                        det.h,
                        json.dumps(det.landmarks_list()) if det.landmarks is not None else None,
                        det.score,
                        det_name,
                        det_version,
                        reason,
                        now,
                        None if height is None else round(height, 1),
                        height_src,
                        det.frame_height_px,
                    ),
                )
                face_ids.append(int(cursor.lastrowid))
            if consensus is not None:
                matched = list(zip(face_ids, consensus, strict=True))
                multimodel.store_detections(self.db, job.sha256, per_model, matched, now)
                for face_id, face in matched:
                    multimodel.sync_flags(
                        self.db, face_id=face_id, check="face_detection", flags=face.flags,
                        details={m: {"score": round(d.score, 3),
                                     "box": [round(d.x), round(d.y), round(d.w), round(d.h)]}
                                 for m, d in face.members.items()},
                        now=now)
            self.db.execute(
                """
                UPDATE analysis_images
                   SET face_count = ?, detector = ?, detector_version = ?, status = ?,
                       reject_reason = ?, analyzed_at = ?
                 WHERE sha256 = ?
                """,
                (
                    len(faces),
                    det_name,
                    det_version,
                    IMAGE_DONE if faces else IMAGE_REJECTED,
                    None if faces else REASON_NO_FACE,
                    now,
                    job.sha256,
                ),
            )
            if faces:
                self.queue.enqueue(job.sha256, STAGE_POSE)
                self.queue.enqueue(job.sha256, STAGE_ATTRIBUTES)
            self.queue.complete(job)
        stats.done += 1
        if not faces:
            stats.rejected[REASON_NO_FACE] += 1
        for _, reason in faces:
            stats.faces[reason or "ok"] += 1

    def _insert_face(self, job: Job, row: Any, det: Detection, reason: Optional[str], height: Optional[float],
                     height_src: Optional[str], det_name: str, det_version: str, now: float) -> int:
        cursor = self.db.execute(
            "INSERT INTO faces (sha256, image_id, x, y, w, h, landmarks_json, det_score, detector, "
            "detector_version, reject_reason, created_at, face_height_px, face_height_src, frame_height_px) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (job.sha256, row["image_id"], det.x, det.y, det.w, det.h,
             json.dumps(det.landmarks_list()) if det.landmarks is not None else None, det.score, det_name,
             det_version, reason, now, None if height is None else round(height, 1), height_src,
             det.frame_height_px))
        return int(cursor.lastrowid)

    def _merge_redetected(self, job: Job, row: Any, faces: list[tuple[Detection, Optional[str]]],
                          heights: list[tuple[Optional[float], Optional[str]]], consensus: Any,
                          per_model: dict[str, tuple[str, list[Detection]]], det_name: str, det_version: str,
                          now: float, stats: StageStats) -> None:
        """``analyze --redetect`` (F12): новые рамки — к старым лицам по IoU, ручное не трогается."""
        from . import redetect

        old = self.db.query_all("SELECT face_id, x, y, w, h, reject_reason, detector FROM faces "
                                "WHERE sha256 = ? ORDER BY face_id", (job.sha256,))
        manual = redetect.manual_faces(self.db, job.sha256)
        pairs = dict((j, i) for i, j in redetect.match(
            [(r["x"], r["y"], r["w"], r["h"]) for r in old], [(d.x, d.y, d.w, d.h) for d, _ in faces]))
        face_ids: list[int] = []
        counts = {"kept": 0, "added": 0, "gone": 0, "manual": 0}
        with self.db.transaction():
            for j, ((det, reason), (height, height_src)) in enumerate(zip(faces, heights, strict=True)):
                if j not in pairs:
                    face_ids.append(self._insert_face(job, row, det, reason, height, height_src, det_name,
                                                      det_version, now))
                    counts["added"] += 1
                    continue
                prev = old[pairs[j]]
                face_id = int(prev["face_id"])
                face_ids.append(face_id)
                counts["kept"] += 1
                if prev["detector"] == "manual":
                    continue  # нарисовано человеком — рамка его
                current = prev["reject_reason"]
                if face_id in manual:
                    new_reason = current  # ручные метки и решения — причина не меняется
                else:
                    new_reason = most_severe(None if current in redetect.DETECTION_REASONS else current, reason)
                self.db.execute(
                    "UPDATE faces SET x = ?, y = ?, w = ?, h = ?, landmarks_json = ?, det_score = ?, detector = ?, "
                    "detector_version = ?, reject_reason = ?, face_height_px = ?, face_height_src = ?, "
                    "frame_height_px = ? WHERE face_id = ?",
                    (det.x, det.y, det.w, det.h,
                     json.dumps(det.landmarks_list()) if det.landmarks is not None else None, det.score,
                     det_name, det_version, new_reason, None if height is None else round(height, 1), height_src,
                     det.frame_height_px, face_id))
            matched_old = set(pairs.values())
            gone = []
            for i, prev in enumerate(old):
                if i in matched_old or prev["detector"] == "manual":
                    continue
                if int(prev["face_id"]) in manual:
                    counts["manual"] += 1  # текущие детекторы его не видят, но человек его размечал — оставить
                    continue
                if prev["reject_reason"] != REASON_NOT_FACE:
                    gone.append(int(prev["face_id"]))
            for face_id in gone:
                # не удаляется: текущие детекторы лица не видят — «не лицо» (вернуть можно разметкой)
                self.db.execute("UPDATE faces SET reject_reason = ? WHERE face_id = ?", (REASON_NOT_FACE, face_id))
                multimodel.close_face_flags(self.db, face_id, now)
            counts["gone"] = len(gone)
            clustering.sync_eligibility(self.db, [int(r["face_id"]) for r in old] + face_ids, now,
                                        model=self.primary)
            if consensus is not None:
                matched = list(zip(face_ids, consensus, strict=True))
                multimodel.store_detections(self.db, job.sha256, per_model, matched, now)
            real = self.db.query_one(
                f"SELECT COUNT(*) AS n FROM faces WHERE sha256 = ? AND COALESCE(reject_reason, '') NOT IN "
                f"({','.join('?' * len(NOT_REAL_FACES))})", (job.sha256, *sorted(NOT_REAL_FACES)))
            total = self.db.query_one("SELECT COUNT(*) AS n FROM faces WHERE sha256 = ?", (job.sha256,))
            has_real = bool(real and int(real["n"]))
            self.db.execute(
                "UPDATE analysis_images SET face_count = ?, detector = ?, detector_version = ?, status = ?, "
                "reject_reason = ?, analyzed_at = ? WHERE sha256 = ?",
                (int(total["n"]) if total else 0, det_name, det_version, IMAGE_DONE,
                 None, now, job.sha256))
            # позы и ответы моделей новых лиц, годность всех — заново (выполненные задания тоже)
            for stage in (STAGE_POSE, STAGE_ATTRIBUTES, STAGE_QUALITY):
                self.queue.requeue_one(job.sha256, stage)
            self.queue.complete(job)
        stats.done += 1
        for key, value in counts.items():
            if value:
                stats.faces[f"redetect_{key}"] += value
        if not has_real:
            stats.faces["redetect_no_real_face"] += 1
        if counts["gone"] or counts["added"]:
            self.log(f"[*] redetect {job.sha256[:12]}: лица остались {counts['kept']}, новые {counts['added']}, "
                     f"не найдены текущими детекторами {counts['gone']}"
                     + (f", с ручной разметкой оставлены {counts['manual']}" if counts["manual"] else ""))

    # --- video: кадры с лицами → картинки анализа ---------------------------------------------

    def _video(self, job: Job, stats: StageStats) -> None:
        """Прочитать видео: детектор на каждом кадре (``video_frame_interval`` = 0) или раз в столько
        секунд; лица связываются в следы (один след — один человек, людей в кадре может быть
        несколько); у каждого следа — лучшие ``video_frames_per_track`` кадров: JPEG в
        ``analysis/video_frames`` и в очередь как обычные картинки (D-066)."""
        row = self.db.query_one("SELECT * FROM analysis_videos WHERE sha256 = ?", (job.sha256,))
        now = self.now()
        if row is None or not row["path"] or not os.path.isfile(os.path.join(self.data_dir, row["path"])):
            with self.db.transaction():
                self.db.execute("UPDATE analysis_videos SET status = 'failed', error = 'missing_file', "
                                "processed_at = ? WHERE sha256 = ?", (now, job.sha256))
                self.queue.complete(job)
            stats.done += 1
            stats.rejected[REASON_MISSING_FILE] += 1
            return
        capture = cv2.VideoCapture(os.path.join(self.data_dir, row["path"]))
        if not capture.isOpened():
            with self.db.transaction():
                self.db.execute("UPDATE analysis_videos SET status = 'failed', error = 'cannot_decode', "
                                "processed_at = ? WHERE sha256 = ?", (now, job.sha256))
                self.queue.complete(job)
            stats.done += 1
            stats.rejected["video_decode_error"] += 1
            return
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = video_tracks.interval_step(fps, self.cfg.video_frame_interval)
        frames_dir = os.path.join(FRAMES_DIRNAME, job.sha256[:2], job.sha256)
        tracker = video_tracks.Tracker()
        seen = index = 0
        last_hash: Optional[str] = None
        # 1) детектор на каждом кадре (или раз в interval): лица связываются в следы — по человеку
        try:
            while True:
                ok = capture.grab()
                if not ok:
                    break
                current, index = index, index + 1
                if current % step:
                    continue
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    break
                seen += 1
                found = [d for d in detect_scaled(self.detector, frame, self.cfg.detect_max_side)
                         if d.score >= self.cfg.video_min_face_score]
                if not found:
                    continue
                from PIL import Image as _Image

                frame_hash = dhash_image(_Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if last_hash and frame_hash and _hamming(frame_hash, last_hash) <= 2:
                    continue  # практически неподвижный кадр — повтор предыдущего, в следы не идёт
                last_hash = frame_hash
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ms = _frame_ms(capture, current, fps)
                tracker.update(ms, [video_tracks.Sighting(ms, (d.x, d.y, d.w, d.h), video_tracks.frame_score(gray, d),
                                                          float(d.score)) for d in found])
        finally:
            capture.release()
        # 2) у каждого следа — лучшие кадры (разнесённые по времени); кадр с несколькими людьми — один раз
        chosen = video_tracks.pick_frames(tracker.tracks, self.cfg.video_frames_per_track)
        wanted = sorted(chosen, key=lambda ms: -max(
            s.score for t in tracker.tracks if t.track_id in chosen[ms] for s in t.sightings if s.frame_ms == ms))
        wanted = set(wanted[:self.cfg.video_max_frames])
        kept: list[tuple[str, str, int, int, int]] = []
        frame_sha: dict[int, str] = {}
        if wanted:
            from .housekeeping import min_size

            min_w, min_h = min_size()
            capture = cv2.VideoCapture(os.path.join(self.data_dir, row["path"]))
            index = 0
            try:
                last = max(wanted)
                while True:
                    ok = capture.grab()
                    if not ok:
                        break
                    current, index = index, index + 1
                    ms = _frame_ms(capture, current, fps)
                    if ms > last:
                        break
                    if ms not in wanted:
                        continue
                    ok, frame = capture.retrieve()
                    if not ok or frame is None:
                        continue
                    if frame.shape[1] < min_w or frame.shape[0] < min_h:
                        continue  # кадр мельче порога фото (300×300 по умолчанию) — как и мелкие картинки, не берём
                    ok, encoded = cv2.imencode(".jpg", frame,
                                               [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg.video_jpeg_quality])
                    if not ok:
                        continue
                    body = encoded.tobytes()
                    sha = hashlib.sha256(body).hexdigest()
                    rel = os.path.join(frames_dir, f"{ms:09d}.jpg")
                    target = os.path.join(self.data_dir, rel)
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    tmp = f"{target}.tmp-{os.getpid()}"
                    with open(tmp, "wb") as fh:
                        fh.write(body)
                    os.replace(tmp, target)
                    kept.append((sha, rel, frame.shape[1], frame.shape[0], ms))
                    frame_sha[ms] = sha
            finally:
                capture.release()
        with self.db.transaction():
            # следы на сохранённых кадрах: после кластеризации лица одного следа сведутся в одну персону
            video_tracks.store(self.db, job.sha256, tracker.tracks, frame_sha)
            for sha, rel, width, height, ms in kept:
                self.db.execute(
                    "INSERT INTO analysis_images (sha256, path, width, height, status, source_kind, "
                    "video_sha256, frame_ms) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?) "
                    "ON CONFLICT(sha256) DO NOTHING",
                    (sha, rel, width, height, SOURCE_VIDEO_FRAME, job.sha256, ms))
                self.queue.enqueue(sha, STAGE_PREFILTER)
            self.db.execute(
                "UPDATE analysis_videos SET status = 'done', duration_s = ?, frames_seen = ?, "
                "frames_kept = ?, error = NULL, processed_at = ? WHERE sha256 = ?",
                (total / fps if total else None, seen, len(kept), now, job.sha256))
            self.queue.complete(job)
        stats.done += 1
        stats.faces["video_frames_kept"] += len(kept)
        stats.faces["video_frames_seen"] += seen

    # --- attributes: несколько моделей → ансамбль → флаги ---------------------------------

    def _manual_landmarks(self, sha256: str, bgr: np.ndarray) -> None:
        """Лицо, нарисованное человеком: найти 5 точек детектором внутри его рамки.

        Рамка остаётся человеческой; точки нужны выравниванию (эмбеддинги, качество,
        часть атрибутов). Не нашлись — модели, которым нужны точки, ответят «нет точек».
        """
        rows = self.db.query_all(
            "SELECT face_id, x, y, w, h FROM faces WHERE sha256 = ? AND detector = 'manual' "
            "AND landmarks_json IS NULL AND reject_reason IS NULL", (sha256,))
        if not rows or self.detector is None:
            return
        img_h, img_w = bgr.shape[:2]
        found: list[tuple[str, int]] = []
        for r in rows:
            x, y, w, h = float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])
            x0, y0 = int(max(0, x - w * 0.6)), int(max(0, y - h * 0.6))
            x1, y1 = int(min(img_w, x + w * 1.6)), int(min(img_h, y + h * 1.6))
            crop = bgr[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            k = max(1.0, 320.0 / max(1, min(crop.shape[:2])))
            scaled = cv2.resize(crop, None, fx=k, fy=k) if k > 1 else crop
            try:
                dets = self.detector.detect(scaled)
            except Exception:  # noqa: BLE001 — не нашли точки — не беда
                continue
            best = None
            for d in dets:
                cx, cy = x0 + (d.x + d.w / 2) / k, y0 + (d.y + d.h / 2) / k
                if d.landmarks is not None and x <= cx <= x + w and y <= cy <= y + h:
                    if best is None or d.score > best.score:
                        best = d
            if best is not None:
                points = [[x0 + float(px) / k, y0 + float(py) / k] for px, py in best.landmarks]
                found.append((json.dumps(points), int(r["face_id"])))
        if found:
            with self.db.transaction():
                for points, face_id in found:
                    self.db.execute("UPDATE faces SET landmarks_json = ? WHERE face_id = ?", (points, face_id))

    def _skip_attributes(self, face: Any, ctx: FaceContext, bgr: np.ndarray, gray: np.ndarray) -> bool:
        """Лицо отбраковано (уже или будет на этапе качества) — атрибуты ему не считаются.

        Причины качества (мелкое, размытое, сильный поворот) известны только после этапа
        quality, который идёт позже; здесь они считаются заранее той же функцией —
        иначе модели работали бы на сотнях «нелиц» (аудит: 86 % флагов — на них).
        """
        if face["reject_reason"] is not None:
            return True
        from . import strict

        if strict.manual_selection(self.db, int(face["face_id"])) == strict.ACCEPT:
            return False  # человек вернул лицо в годные — модели должны его посмотреть
        quality = assess_face(bgr, ctx.detection, self.cfg, gray=gray)
        return quality_reject_reason(quality, ctx.detection, self.cfg) is not None

    def _not_face_after_gate(self, face: Any, face_id: int, results: list[tuple[int, str, str, list]]) -> bool:
        """После моделей разбора лица: видно ли лицо (``not_face`` — нет). Ручные — всегда да."""
        if face["detector"] == "manual":
            return False
        values = [p.value_num for fid, _, _, preds in results if fid == face_id for p in preds
                  if p.attribute == "visible_pct" and p.value_num is not None]
        visible = (sum(values) / len(values)) if values else multimodel.stored_visible_pct(self.db, face_id)
        return false_face_reason(self.cfg, visible_pct=visible) == REASON_NOT_FACE

    def refilter_false_faces(self) -> int:
        """Годные лица, которые по сохранённым данным — ``not_face``: отбраковать.

        Для баз, разобранных до фильтра ложных лиц: модели заново не запускаются,
        решают уже сохранённые разбор лица, рамки детекторов и точки. Лицо выходит из
        персоны, его флаги закрываются. Повторный вызов ничего не меняет.
        """
        now = self.now()
        changed = 0
        # и отбракованные по причине легче «не лица» (не фото, мелкое, поворот…): до D-098 «не фото» было
        # тяжелее «не лица», и логотип оставался «лицом на рисунке». Дубль и ручные решения — не трогаются
        lighter = [r for r in REJECT_SEVERITY[REJECT_SEVERITY.index(REASON_NOT_FACE) + 1:]
                   if r not in (REASON_LOW_CONFIDENCE, REASON_MANUAL_REJECTED)]
        marks = ",".join("?" * len(lighter))
        rows = self.db.query_all(
            f"SELECT face_id, sha256, reject_reason, det_score, detector FROM faces "
            f"WHERE reject_reason IS NULL OR reject_reason IN ({marks}) ORDER BY face_id", tuple(lighter))
        for r in rows:
            face_id = int(r["face_id"])
            reason = None
            if multimodel.stored_false_face(self.db, face_id, self.cfg) == REASON_NOT_FACE:
                reason = REASON_NOT_FACE
            elif (r["reject_reason"] is not None and r["detector"] != "manual" and r["det_score"] is not None
                  and float(r["det_score"]) < self.cfg.min_det_score):
                reason = REASON_LOW_CONFIDENCE  # уже отбраковано легче, а детектор не уверен
            if reason is None:
                continue
            with self.db.transaction():
                self.db.execute("UPDATE faces SET reject_reason = ? WHERE face_id = ?", (reason, face_id))
                clustering.detach_faces(self.db, [face_id], now, model=self.primary)
                multimodel.close_face_flags(self.db, face_id, now)
                # число людей на снимке и лучший кадр — пересчитает этап качества
                self.queue.requeue_one(r["sha256"], STAGE_QUALITY)
            changed += 1
        if changed:
            with self.db.transaction():
                clustering.update_best_shots(self.db, now)
        return changed

    def refilter_low_quality(self) -> int:
        """Порог качества лица сменился (или появился): картинки, где он меняет судьбу лица, — на этап качества.

        Решает сохранённая оценка ``face_quality``; сам этап качества пересчитает причину, число
        людей на снимке и лучший кадр. Вернуть, сколько картинок поставлено.
        """
        from . import quality_bench

        fq_min = quality_bench.threshold(self.cfg)
        rows = self.db.query_all(
            "SELECT DISTINCT f.sha256, f.reject_reason, e.value_num FROM faces f "
            "JOIN analysis_images a ON a.sha256 = f.sha256 AND a.status != 'rejected' "
            "LEFT JOIN face_attribute_ensemble e ON e.face_id = f.face_id AND e.attribute = 'face_quality' "
            "WHERE f.reject_reason IS NULL OR f.reject_reason = ?", (REASON_LOW_QUALITY,))
        stale = set()
        for r in rows:
            low = fq_min is not None and r["value_num"] is not None and float(r["value_num"]) < fq_min
            if low != (r["reject_reason"] == REASON_LOW_QUALITY):
                stale.add(r["sha256"])
        with self.db.transaction():
            for sha in sorted(stale):
                self.queue.requeue_one(sha, STAGE_QUALITY)
        return len(stale)

    def _attributes(self, job: Job, stats: StageStats) -> None:
        row = self._image_row(job.sha256)
        faces = self._faces(job.sha256)
        if row is None or row["status"] == IMAGE_REJECTED or not faces:
            self._complete(job)
            stats.done += 1
            return
        computed = 0
        # анализ шёл на старой заливке прозрачности — все модели заново (рамки лиц те же)
        refill = alpha.is_stale(row["alpha_fill"])
        if self.attribute_models:
            image = self._load_image(job, row, stats)
            if image is None:
                return
            bgr = to_bgr(image)
            self._manual_landmarks(job.sha256, bgr)
            faces = self._faces(job.sha256)  # точки ручных лиц могли появиться
            now = self.now()
            rules = self.rules or multimodel.load_rules(self.db)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            # «несколько лиц» — только настоящие лица (ревью 4.12 п. 8): ложные срабатывания детектора
            # (узор, экран, «не лицо») и убранные вручную не считаются
            real_count = sum(1 for f in faces if (f["reject_reason"] or "") not in NOT_REAL_FACES)
            contexts = [(int(f["face_id"]), FaceContext(bgr, _detection_from_row(f), face_count=max(1, real_count)))
                        for f in faces]
            # модели «ворот» (разбор лица, окклюзия) — первыми: по видимой доле лица ложное
            # лицо отсеивается до остальных моделей
            ordered = sorted(self.attribute_models.items(),
                             key=lambda item: "visible_pct" not in getattr(item[1], "attributes", ()))
            # модели считают вне транзакции (долго), пишется всё одной транзакцией на картинку
            results: list[tuple[int, str, str, list]] = []
            not_faces: list[int] = []
            accepted: list[int] = []  # годные лица (им — атрибуты и ответы зондов)
            neighbours = self._neighbours(faces)
            for (face_id, ctx), face in zip(contexts, faces, strict=True):
                if self._skip_attributes(face, ctx, bgr, gray):
                    continue  # отбракованное лицо: атрибуты и флаги ему не нужны
                accepted.append(face_id)
                # соседние лица закрыты: модели с запасом вокруг лица видят только его (D-063);
                # снимок-копия — только на время этого лица
                ctx, iso_tag = self._isolated(ctx, bgr, neighbours.get(face_id))
                gate_done = False
                for name, model in ordered:
                    is_gate = "visible_pct" in getattr(model, "attributes", ())
                    if not is_gate and not gate_done:
                        gate_done = True
                        if self._not_face_after_gate(face, face_id, results):
                            not_faces.append(face_id)
                            break
                    force = name in self.force_models or refill
                    version = model.version + iso_tag
                    if not force and multimodel.has_predictions(self.db, face_id, name, version):
                        continue
                    try:
                        preds = model.predict(ctx)
                    except Exception as exc:  # noqa: BLE001 — одна модель не роняет лицо
                        self.log(f"[!] {name}: лицо {face_id}: {type(exc).__name__}: {exc}")
                        continue
                    results.append((face_id, name, version, preds))
                else:
                    if not gate_done and self._not_face_after_gate(face, face_id, results):
                        not_faces.append(face_id)
            image_vectors = []
            for name, model in self.attribute_models.items():
                if hasattr(model, "image_embedding") and contexts:
                    try:
                        image_vectors.append((name, model.version, model.image_embedding(contexts[0][1])))
                    except Exception as exc:  # noqa: BLE001
                        self.log(f"[!] {name}: эмбеддинг картинки: {type(exc).__name__}: {exc}")
            with self.db.transaction():
                for face_id, name, version, preds in results:
                    computed += multimodel.store_predictions(self.db, face_id, name, version, preds, now)
                for name, version, vector in image_vectors:
                    multimodel.store_image_embedding(self.db, job.sha256, row["image_id"], name,
                                                     version, vector, now)
                for face_id in not_faces:
                    self.db.execute("UPDATE faces SET reject_reason = ? WHERE face_id = ?",
                                    (REASON_NOT_FACE, face_id))
                    multimodel.close_face_flags(self.db, face_id, now)
                    stats.faces[REASON_NOT_FACE] += 1
                for face_id, _ in contexts:
                    multimodel.recompute_ensemble(self.db, face_id, rules, now)
                if refill:
                    self._mark_refilled(job.sha256)
                if results or not_faces:
                    # новые ответы (в т.ч. моделей качества) — качество и лучший снимок пересчитать
                    self.queue.requeue_one(job.sha256, STAGE_QUALITY)
                else:
                    self.queue.enqueue(job.sha256, STAGE_QUALITY)
                self.queue.complete(job)
            try:  # дообучение: ответы внедрённых зондов (без зондов — ничего)
                from . import probes
                probes.predict_for_faces(self.db, [fid for fid in accepted if fid not in not_faces],
                                         clip_model=self.attribute_models.get("clip_b16"),
                                         images={job.sha256: bgr}, now=now, log=self.log)
            except ImportError:
                pass
            except Exception as exc:  # noqa: BLE001 — зонды не роняют анализ
                self.log(f"[!] зонды: {type(exc).__name__}: {exc}")
        else:
            with self.db.transaction():
                if refill:
                    self._mark_refilled(job.sha256)
                self.queue.enqueue(job.sha256, STAGE_QUALITY)
                self.queue.complete(job)
        stats.done += 1
        stats.faces["predictions"] += computed

    def _neighbours(self, faces: list[Any]) -> dict[int, dict[str, Any]]:
        """Лица снимка (с рамками детекторов) и их соседи — для ``isolate`` (выключено — пусто)."""
        if not getattr(self.cfg, "face_isolate_models", True) or len(faces) < 2:
            return {}
        return {f["face_id"]: f for f in isolate.with_others(self.db.query_all, faces, NOT_REAL_FACES)}

    @staticmethod
    def _isolated(ctx: FaceContext, bgr: np.ndarray, face: Optional[dict[str, Any]]) -> tuple[FaceContext, str]:
        """Контекст лица на снимке с закрытыми соседями и приписка версии (``isolate.tag``)."""
        if face is None:
            return ctx, ""
        image, covered = isolate.isolate(bgr, face, face["others"])
        if not covered:
            return ctx, ""
        return FaceContext(image, ctx.detection, face_count=ctx.face_count), isolate.tag(covered)

    def _mark_refilled(self, sha256: str) -> None:
        """Модели картинки пересчитаны на текущей заливке прозрачности (внутри транзакции)."""
        self.db.execute("UPDATE analysis_images SET alpha_fill = ? WHERE sha256 = ?",
                        (alpha.ALPHA_FILL_TAG, sha256))

    # --- pose: поза головы и фильтр «анфас» ------------------------------------------------

    def _get_pose_filter(self):
        if self.pose_filter is None:
            from .pose.runtime import PoseFilter

            self.pose_filter = PoseFilter.from_config(self.cfg, log=self.log)
            self.log(f"[*] поза: {self.pose_filter.source}")
        return self.pose_filter

    def _pose(self, job: Job, stats: StageStats) -> None:
        """Оценщики позы по каждому лицу (кроме ложных) → ``face_pose`` / ``face_pose_decision``.

        Решение применяет этап качества (отказ ``pose_not_frontal`` / ``pose_tilted``,
        «под вопросом» — вопрос человеку); поэтому после позы качество пересчитывается.
        """
        from .pose import store as pose_store
        from .pose.types import PoseInput

        row = self._image_row(job.sha256)
        faces = [f for f in self._faces(job.sha256) if f["reject_reason"] not in NOT_REAL_FACES]
        if row is None or row["status"] == IMAGE_REJECTED or not faces or not self.cfg.pose_filter:
            self._complete(job)
            stats.done += 1
            return
        image = self._load_image(job, row, stats)
        if image is None:
            return
        bgr = to_bgr(image)
        flt = self._get_pose_filter()
        version = flt.version()
        results = []
        neighbours = self._neighbours(self._faces(job.sha256))
        for face in faces:
            det = _detection_from_row(face)
            # соседние лица закрыты: оценщики (MediaPipe ищет лицо в кропе сам) — по своему лицу (D-063)
            ctx, iso_tag = self._isolated(FaceContext(bgr, det), bgr, neighbours.get(int(face["face_id"])))
            out = flt.evaluate(PoseInput(ctx.bgr, (det.x, det.y, det.w, det.h), det.landmarks, det.score))
            results.append((int(face["face_id"]), out, iso_tag))
            stats.faces[out.decision.reason or "pose_ok"] += 1
        now = self.now()
        with self.db.transaction():
            for face_id, out, iso_tag in results:
                pose_store.store_outcome(self.db, face_id, out, version + iso_tag, now)
            # решение применяет качество: если оно уже было — пересчитать
            if self.db.query_one("SELECT 1 AS x FROM analysis_jobs WHERE sha256 = ? AND stage = ?",
                                 (job.sha256, STAGE_QUALITY)):
                self.queue.requeue_one(job.sha256, STAGE_QUALITY)
            self.queue.complete(job)
        stats.done += 1

    # --- quality ---------------------------------------------------------------------

    def _faces(self, sha256: str) -> list[Any]:
        return self.db.query_all(
            "SELECT * FROM faces WHERE sha256 = ? ORDER BY face_id", (sha256,)
        )

    def _model_quality(self, face_ids: list[int]) -> dict[int, float]:
        """Ансамбль обученных оценок качества (face_quality 0–100) → 0..1 по лицам."""
        if not face_ids:
            return {}
        rows = self.db.query_all(
            f"SELECT face_id, value_num FROM face_attribute_ensemble WHERE attribute = 'face_quality' "
            f"AND value_num IS NOT NULL AND face_id IN ({','.join('?' * len(face_ids))})", face_ids)
        return {int(r["face_id"]): min(1.0, max(0.0, float(r["value_num"]) / 100.0)) for r in rows}

    def _quality(self, job: Job, stats: StageStats) -> None:
        row = self._image_row(job.sha256)
        faces = self._faces(job.sha256)
        if row is None or row["status"] == IMAGE_REJECTED or not faces:
            self._complete(job)
            stats.done += 1
            return
        image = self._load_image(job, row, stats)
        if image is None:
            return
        bgr = to_bgr(image)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        fiqa = self._model_quality([int(f["face_id"]) for f in faces])
        results = []
        from . import quality_bench
        from .pose import store as pose_store

        fq_min = quality_bench.threshold(self.cfg)  # порог «непригодно» (0–100) или None
        from . import strict

        manual = strict.manual_selections(self.db, [int(f["face_id"]) for f in faces])

        pose_flags: list[tuple[int, Optional[dict]]] = []  # лицо → итог позы «под вопросом» (или None)
        for face in faces:
            det = _detection_from_row(face)
            quality = assess_face(bgr, det, self.cfg, gray=gray)
            if int(face["face_id"]) in fiqa:
                components = {**quality.components(), "fiqa": fiqa[int(face["face_id"])]}
                quality.total = weighted_total(components, self.cfg.normalized_weights())
            # причины фильтра позы и порога качества пересчитываются каждый раз (выбор/пороги могли смениться)
            previous = (None if face["reject_reason"] in pose_store.POSE_REASONS
                        or face["reject_reason"] in RECOMPUTED_REASONS else face["reject_reason"])
            pose_reason, pose_uncertain = None, None
            if self.cfg.pose_filter and face["reject_reason"] not in NOT_REAL_FACES:
                decision, why = pose_store.effective(self.db, int(face["face_id"]))
                if decision == "reject":
                    pose_reason = why
                elif decision == "uncertain":
                    pose_uncertain = pose_store.decision_of(self.db, int(face["face_id"]))
            fq = fiqa.get(int(face["face_id"]))
            low = REASON_LOW_QUALITY if fq_min is not None and fq is not None and fq * 100.0 < fq_min else None
            # строгий отбор (D-057): «не живое лицо», грубые нарушения «как на паспорт»
            strict_reason = (strict.strict_reasons(self.db, int(face["face_id"]), self.cfg)
                             if face["reject_reason"] not in NOT_REAL_FACES else None)
            reason = most_severe(previous, quality_reject_reason(quality, det, self.cfg), pose_reason, low,
                                 strict_reason)
            # ручное решение «всё же годное» / «подтвердить отказ» — последним: анализ его не перетирает
            reason = strict.final_reason(reason, manual.get(int(face["face_id"])))
            pose_flags.append((int(face["face_id"]), pose_uncertain if reason is None else None))
            results.append((face, quality, reason))
        now = self.now()
        weights = weights_json(self.cfg)
        eligible = any(clustering.is_cluster_eligible(reason) for _, _, reason in results)
        with self.db.transaction():
            for face, quality, reason in results:
                self.db.execute(
                    """
                    INSERT INTO face_quality (face_id, yaw, pitch, roll, pose_score, sharpness,
                        sharpness_score, inter_eye_px, resolution_score, exposure_score,
                        eyes_open_score, occlusion_score, centering_score, total,
                        weights_json, computed_at, blur_px)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(face_id) DO UPDATE SET
                        yaw = excluded.yaw, pitch = excluded.pitch, roll = excluded.roll,
                        pose_score = excluded.pose_score, sharpness = excluded.sharpness,
                        sharpness_score = excluded.sharpness_score,
                        inter_eye_px = excluded.inter_eye_px,
                        resolution_score = excluded.resolution_score,
                        exposure_score = excluded.exposure_score,
                        eyes_open_score = excluded.eyes_open_score,
                        occlusion_score = excluded.occlusion_score,
                        centering_score = excluded.centering_score,
                        total = excluded.total, weights_json = excluded.weights_json,
                        computed_at = excluded.computed_at, blur_px = excluded.blur_px
                    """,
                    (
                        int(face["face_id"]),
                        quality.yaw,
                        quality.pitch,
                        quality.roll,
                        quality.pose_score,
                        quality.sharpness,
                        quality.sharpness_score,
                        quality.inter_eye_px,
                        quality.resolution_score,
                        quality.exposure_score,
                        quality.eyes_open_score,
                        quality.occlusion_score,
                        quality.centering_score,
                        quality.total,
                        weights,
                        now,
                        quality.blur_px,
                    ),
                )
                if reason != face["reject_reason"]:
                    self.db.execute(
                        "UPDATE faces SET reject_reason = ? WHERE face_id = ?",
                        (reason, int(face["face_id"])),
                    )
                if reason is not None:
                    # отбракованное лицо: открытые флаги закрыть — решать по нему нечего
                    multimodel.close_face_flags(self.db, int(face["face_id"]), now)
            for face_id, uncertain in pose_flags:
                from .ensemble import FlagSpec

                flags = [FlagSpec("pose_uncertain", 0.7, pose_store.flag_text(uncertain))] if uncertain else []
                multimodel.sync_flags(self.db, face_id=face_id, check=pose_store.POSE_CHECK, flags=flags,
                                      details=uncertain or {}, now=now, reasons=("pose_uncertain",))
            # лица ↔ персоны (контракт F1, ревью 4.12 п. 10): стало негодным (не живое, мелкое…) — из персоны
            # выходит (лучший кадр пересчитает этап best); годное без персоны (снижен порог, «всё же годное»)
            # — снимок снова на embed / cluster (requeue_one: выполненное задание enqueue не тронул бы)
            synced = clustering.sync_eligibility(self.db, [int(face["face_id"]) for face, _, _ in results], now,
                                                 model=self.primary)
            # сводка по картинке (люди, качество) — представление v_image_summary, не таблица (D-067)
            if eligible and job.sha256 not in synced["queued"]:  # type: ignore[operator]
                self.queue.enqueue(job.sha256, STAGE_EMBED)
            self.queue.complete(job)
        stats.done += 1
        for _, _, reason in results:
            stats.faces[reason or "ok"] += 1

    # --- embed -----------------------------------------------------------------------

    def _embed(self, job: Job, stats: StageStats) -> None:
        if self.embedder is None:
            with self.db.transaction():
                self.queue.skip(job, f"{SKIP_NO_MODEL} {self.embedder_message or 'нет эмбеддера'}")
            stats.skipped += 1
            stats.note = self.embedder_message or "эмбеддер недоступен"
            return
        row = self._image_row(job.sha256)
        if row is None or row["status"] == IMAGE_REJECTED:
            self._complete(job)
            stats.done += 1
            return
        faces = [f for f in self._faces(job.sha256) if clustering.is_cluster_eligible(f["reject_reason"])]
        ids = [int(f["face_id"]) for f in faces]
        # основной вектор — только в face_embeddings (копии в faces нет, D-067); вектор каждой
        # модели — один раз: новая модель профиля досчитывается на старых лицах (D-069)
        done = {e.name: clustering.with_primary_vector(self.db, ids, e.name) for e in self.embedders}
        todo = [(face, [e for e in self.embedders if int(face["face_id"]) not in done[e.name]]) for face in faces]
        todo = [(face, wanted) for face, wanted in todo if wanted]
        vectors: list[tuple[int, np.ndarray]] = []
        extra: list[tuple[int, str, str, np.ndarray]] = []
        if todo:
            image = self._load_image(job, row, stats)
            if image is None:
                return
            bgr = to_bgr(image)
            for face, wanted in todo:
                det = _detection_from_row(face)
                if self.embedder in wanted:
                    vector = self.embedder.embed(bgr, det)
                    if vector is not None:
                        vectors.append((int(face["face_id"]), vector))
                for other in [e for e in wanted if e is not self.embedder]:
                    try:
                        more = other.embed(bgr, det)
                    except Exception as exc:  # noqa: BLE001 — второе мнение не роняет основное
                        self.log(f"[!] эмбеддер {other.name}: {type(exc).__name__}: {exc}")
                        continue
                    if more is not None:
                        extra.append((int(face["face_id"]), other.name, other.version, more))
        now = self.now()
        with self.db.transaction():
            for face_id, vector in vectors:
                multimodel.store_embedding(self.db, face_id, self.embedder.name,
                                           self.embedder.version, vector, now)
            for face_id, name, version, vector in extra:
                multimodel.store_embedding(self.db, face_id, name, version, vector, now)
            ready = self.db.query_one(
                "SELECT COUNT(*) AS n FROM faces f WHERE f.sha256 = ? AND EXISTS (SELECT 1 FROM "
                "face_embeddings e WHERE e.face_id = f.face_id AND e.model_name = ?)",
                (job.sha256, self.embedder.name),
            )
            if ready and int(ready["n"]):
                # годное лицо с вектором, но без персоны (стало годным после кластеризации) — cluster заново
                # (контракт F1: requeue_one и для выполненного задания)
                # только лица с вектором: без него sync_eligibility вернул бы снимок на этот же этап embed
                have = set(done.get(self.embedder.name) or ()) | {fid for fid, _ in vectors}
                synced = clustering.sync_eligibility(self.db, [fid for fid in ids if fid in have], now,
                                                     model=self.primary)
                if job.sha256 not in synced["queued"]:  # type: ignore[operator]
                    self.queue.enqueue(job.sha256, STAGE_CLUSTER)
            self.queue.complete(job)
        stats.done += 1
        stats.faces["embedded"] += len(vectors)

    # --- cluster ---------------------------------------------------------------------

    def _cluster(self, job: Job, stats: StageStats) -> None:
        index = self._person_index
        assert index is not None
        row = self._image_row(job.sha256)
        if row is None or row["status"] == IMAGE_REJECTED or row["near_dup_of"]:
            self._complete(job)
            stats.done += 1
            return
        rows = self.db.query_all(
            f"""
            SELECT f.face_id AS face_id, {clustering.PRIMARY_VECTOR_COLS}, f.reject_reason AS reject_reason
              FROM faces AS f
              {clustering.PRIMARY_VECTOR_JOIN}
              LEFT JOIN face_person AS fp ON fp.face_id = f.face_id
             WHERE f.sha256 = ? AND fp.face_id IS NULL
             ORDER BY f.face_id
            """,
            (self.primary, job.sha256),
        )
        face_ids: list[int] = []
        vectors: list[np.ndarray] = []
        for face in rows:
            if not clustering.is_cluster_eligible(face["reject_reason"]):
                continue
            vector = from_blob(face["embedding"], face["embedding_dim"])
            if vector is None or (index.dim is not None and vector.size != index.dim):
                continue
            face_ids.append(int(face["face_id"]))
            vectors.append(vector)
        # ручные решения о личности и согласие вторых моделей ниже основного порога (D-NEW)
        plan = clustering.plan_image(
            self.db,
            face_ids,
            np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32),
            index,
            self.cfg.threshold_for(self.primary),
            model=self.primary,
        )
        now = self.now()
        applied: list[tuple[Optional[int], int, np.ndarray]] = []
        with self.db.transaction():
            for assignment, vector in zip(plan, vectors, strict=True):  # по назначению на лицо
                if assignment.person_id is None:
                    cursor = self.db.execute(
                        "INSERT INTO persons (centroid, n_faces, embedder, created_at, updated_at) "
                        "VALUES (?, 1, ?, ?, ?)",
                        (to_blob(vector), self.primary, now, now),
                    )
                    person_id = int(cursor.lastrowid)
                    applied.append((None, person_id, vector))
                else:
                    person_id = assignment.person_id
                    centroid, count = index.preview_member(person_id, vector)
                    self.db.execute(
                        "UPDATE persons SET centroid = ?, n_faces = ?, updated_at = ? "
                        "WHERE person_id = ?",
                        (to_blob(centroid), count, now, person_id),
                    )
                    applied.append((person_id, person_id, vector))
                self.db.execute(
                    "INSERT INTO face_person (face_id, person_id, similarity, assigned_at) "
                    "VALUES (?, ?, ?, ?)",
                    (assignment.face_id, person_id, assignment.similarity, now),
                )
            self.queue.complete(job)
        # индекс в памяти — только после успешного COMMIT
        for existing, person_id, vector in applied:
            if existing is None:
                index.add_person(person_id, vector)
            else:
                index.add_member(person_id, vector)
        if len(self.embedders) > 1:
            joined = [(a.face_id, a.person_id) for a in plan if a.person_id is not None]
            if joined:
                with self.db.transaction():
                    for face_id, person_id in joined:
                        self._identity_check(face_id, person_id, now)
        stats.done += 1
        stats.faces["new_person"] += sum(1 for a in plan if a.person_id is None)
        stats.faces["joined"] += sum(1 for a in plan if a.person_id is not None)

    def _identity_check(self, face_id: int, person_id: int, now: float) -> None:
        """Модели-эмбеддеры по-разному отвечают «тот же ли это человек» — флаг."""
        others = [int(r["face_id"]) for r in self.db.query_all(
            "SELECT face_id FROM face_person WHERE person_id = ? AND face_id != ? LIMIT 50",
            (person_id, face_id))]
        if not others:
            return
        verdicts: dict[str, tuple[float, str]] = {}
        for model in self.embedders:
            mine = self.db.query_one(
                "SELECT vector, dim FROM face_embeddings WHERE face_id = ? AND model_name = ?",
                (face_id, model.name))
            if mine is None:
                continue
            me = from_blob(mine["vector"], mine["dim"])
            rows = self.db.query_all(
                f"SELECT vector, dim FROM face_embeddings WHERE model_name = ? AND face_id IN "
                f"({','.join('?' * len(others))})", (model.name, *others))
            sims = [float(me @ from_blob(r["vector"], r["dim"])) for r in rows]
            if not sims:
                continue
            sim = sum(sims) / len(sims)
            thr = identity.threshold(model.name)
            verdict = ("same" if sim >= thr + IDENTITY_MARGIN
                       else "different" if sim <= thr - IDENTITY_MARGIN else "unsure")
            verdicts[model.name] = (sim, verdict)
        sure = {v for _, v in verdicts.values() if v != "unsure"}
        flags = []
        if len(sure) > 1:
            text = "; ".join(f"{m}: {v} {s:.2f}" for m, (s, v) in verdicts.items())
            flags.append(multimodel.FlagSpec("identity_disagree", 0.7, text))
        best = self.db.query_one("SELECT best_face_id FROM persons WHERE person_id = ?", (person_id,))
        pair = (face_id, int(best["best_face_id"]) if best and best["best_face_id"] else others[0])
        multimodel.sync_flags(self.db, face_id=None, check="identity", flags=flags,
                              details={m: {"similarity": round(s, 4), "verdict": v}
                                       for m, (s, v) in verdicts.items()},
                              now=now, person_id=person_id, pair=pair)

    # --- глобальные шаги ---------------------------------------------------------------

    def recluster(self) -> dict[str, Any]:
        self._primary = None
        result = clustering.recluster_all(
            self.db,
            self.cfg.threshold_for(self.primary),
            max_faces=self.cfg.recluster_max_faces,
            now=self.now(),
            model=self.primary,
        )
        self._person_index = None
        return result

    def best(self) -> dict[str, int]:
        return clustering.update_best_shots(self.db, self.now())


def close_stuck_pending(db: Database, now: float) -> int:
    """Разовая правка (ревью 4.12, п. 9): снимки «ждут анализа», хотя лица найдены и поиск лиц выполнен.

    Так оставлял их повторный prefilter до исправления ``Pipeline._detect`` (ветка «лица уже есть»).
    Без своей транзакции не вызывать посреди чужой; повтор ничего не меняет. Вернуть, сколько закрыто."""
    cursor = db.execute(
        """
        UPDATE analysis_images
           SET status = 'done', reject_reason = NULL, analyzed_at = COALESCE(analyzed_at, ?),
               face_count = (SELECT COUNT(*) FROM faces f WHERE f.sha256 = analysis_images.sha256)
         WHERE status = 'pending'
           AND EXISTS (SELECT 1 FROM faces f WHERE f.sha256 = analysis_images.sha256)
           AND EXISTS (SELECT 1 FROM analysis_jobs j WHERE j.sha256 = analysis_images.sha256
                       AND j.stage = 'detect' AND j.status = 'done')
        """,
        (now,))
    return cursor.rowcount or 0


def _hamming(a: str, b: str) -> int:
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    except ValueError:
        return 64


def normalize_stages(stages: Iterable[str]) -> list[str]:
    """«all» → все этапы; иначе — указанные, в каноническом порядке."""
    wanted = {s.strip().lower() for s in stages if s and s.strip()}
    if not wanted or "all" in wanted:
        return list(ALL_STAGES)
    unknown = wanted - set(ALL_STAGES)
    if unknown:
        raise ValueError(f"неизвестные этапы: {', '.join(sorted(unknown))}")
    return [s for s in ALL_STAGES if s in wanted]


def run_analysis(
    cfg: Optional[AnalysisConfig] = None,
    stages: Iterable[str] = ("all",),
    limit: Optional[int] = None,
    *,
    detector: Optional[FaceDetector] = None,
    embedder: Optional[FaceEmbedder] = None,
    detector_choice: str = "auto",
    recluster: bool = False,
    attribute_models: Optional[dict[str, Any]] = None,
    force_models: Optional[Iterable[str]] = None,
    profile: Optional[str] = None,
    reanalyze: bool = False,
    download_models: bool = False,
    reuse_models: bool = False,
    batch: Optional[int] = None,
    max_attempts: Optional[int] = None,
    collector_db: Optional[str] = None,
    analysis_db: Optional[str] = None,
    data_dir: Optional[str] = None,
    now: Callable[[], float] = time.time,
    log: Callable[[str], None] = print,
    use_lock: bool = True,
    pose_backend: Optional[str] = None,
    pose_filter: Optional[Any] = None,
    retry_failed_hours: Optional[float] = None,
    height_meter: Optional[Any] = None,
    gate: Optional[Callable[[], None]] = None,
    redetect: bool = False,
) -> dict[str, Any]:
    """Прогнать этапы анализа и вернуть сводку (словарь, пригодный для JSON).

    ``detector``/``embedder`` — готовые объекты (тесты подставляют поддельные);
    не переданы — создаются по ``detector_choice`` и весам в ``models_dir()``.
    ``limit`` — сколько заданий максимум взять на каждом этапе.
    Модели качаются только при ``download_models=True``.
    ``pose_backend`` — оценщик позы вместо выбранного (``--pose-backend``); ``pose_filter`` —
    готовый фильтр (тесты). ``retry_failed_hours`` — задания с кончившимися попытками, последняя
    раньше стольких часов назад, — ещё одна попытка (проверка полноты, D-069). ``height_meter`` —
    измеритель высоты лица (D-078, тесты); не передан — MediaPipe, если модели не подставлены.
    ``gate`` — режим idle: вызывается перед каждым снимком и перед поиском дублей фото и папками; ждёт,
    пока идёт сбор (вне транзакций — замок записи базы не держится). ``redetect`` — ``analyze --redetect``
    (F12): снимки, разобранные другим набором детекторов, и «лиц нет» — поиск лиц заново (``redetect.py``).

    В конце проход записывает в ``analysis_state``, какими моделями он шёл, а полный — ещё и
    отпечаток кода, весов и настроек (``completeness``): по нему проверка полноты видит правки.
    """
    # копия: флаги CLI не должны менять объект настроек вызывающего
    cfg = dataclasses.replace(cfg) if cfg is not None else load_config(warn=log)
    if batch:
        cfg.batch_size = int(batch)
    if max_attempts:
        cfg.max_attempts = int(max_attempts)
    stage_list = normalize_stages(stages)
    collector_path = collector_db or base_config.db_path()
    analysis_path = analysis_db or base_config.analysis_db_path()
    dataset_root = data_dir or base_config.data_dir()
    summary: dict[str, Any] = {
        "collector_db": os.path.abspath(collector_path),
        "analysis_db": os.path.abspath(analysis_path),
        "stages": {},
        "messages": [],
    }

    def note(message: str) -> None:
        summary["messages"].append(message)
        log(f"[*] {message}")

    # полный проход: все этапы, без предела и «заново» — после него посчитано всё, что видит код
    full_pass = stage_list == list(ALL_STAGES) and limit is None and not reanalyze

    def body() -> None:
        from . import completeness

        # отпечаток — до работы: правка во время прохода должна дать новую сверку
        print_now = completeness.fingerprint(cfg) if full_pass else None
        skipped_models: dict[str, dict[str, str]] = {"attributes": {}, "embed": {}}
        identity_wait = ""  # модель личности профиля не загрузилась — векторы и персоны ждут
        # модели — уже под замком: второй экземпляр не должен качать веса зря
        active_detector, active_embedder = detector, embedder
        detector_message = embedder_message = ""
        extra_detectors: list[Any] = []
        extra_embedders: list[Any] = []
        attr_models = dict(attribute_models) if attribute_models is not None else {}
        # зоопарк — только когда модели не подставлены явно (тесты подставляют свои)
        use_zoo = detector is None and embedder is None and attribute_models is None
        prof = profile or cfg.profile
        if use_zoo:
            from .zoo import registry as zoo

            if download_models:
                for name in zoo.select(prof, enable=cfg.enable_models, disable=cfg.disable_models):
                    for weight in zoo.ZOO[name].weights:
                        if not models.is_available(weight):
                            models.download_model(weight, log=log)
            wanted = lambda task: zoo.select(prof, task=task, enable=cfg.enable_models,  # noqa: E731
                                             disable=cfg.disable_models)
            if STAGE_DETECT in stage_list or STAGE_VIDEO in stage_list:
                loaded = zoo.load(wanted("detect"), log=log, reuse=reuse_models)
                extra_detectors = list(loaded.instances.values())
            if STAGE_EMBED in stage_list or STAGE_CLUSTER in stage_list:
                want_embed = wanted("embed")
                loaded = zoo.load(want_embed, log=log, reuse=reuse_models)
                instances = dict(loaded.instances)
                skipped_models["embed"] = dict(loaded.skipped)
                identity = cfg.cluster_embedder
                if identity in want_embed and identity not in instances:
                    # модель личности профиля не загрузилась: ещё попытки с паузой; нет — лица ждут её,
                    # а не уходят молча в шкалу SFace (персоны иначе пересобирались бы при каждой смене)
                    for _attempt in range(IDENTITY_LOAD_RETRIES):
                        time.sleep(IDENTITY_RETRY_PAUSE)
                        again = zoo.load([identity], log=log, reuse=reuse_models)
                        if identity in again.instances:
                            instances[identity] = again.instances[identity]
                            skipped_models["embed"].pop(identity, None)
                            break
                        skipped_models["embed"][identity] = again.skipped.get(identity, "не загрузилась")
                    if identity not in instances:
                        identity_wait = (f"модель личности {identity} не загрузилась "
                                         f"({skipped_models['embed'].get(identity, '?')}): векторы лиц и персоны "
                                         "ждут её; повтор — следующим проходом")
                        log(f"[!] {identity_wait}")
                        summary["messages"].append(identity_wait)
                        report("analysis_identity_model", identity, identity_wait, quiet=True)
                extra_embedders = sorted(instances.values(), key=lambda e: e.name != cfg.cluster_embedder)
            if STAGE_ATTRIBUTES in stage_list:
                loaded = zoo.load(wanted("attributes"), log=log, reuse=reuse_models)
                attr_models = loaded.instances
                skipped_models["attributes"] = dict(loaded.skipped)
            note(f"профиль {prof}: детекторы {[d.name for d in extra_detectors] or '—'}, "
                 f"эмбеддеры {[e.name for e in extra_embedders] or '—'}, "
                 f"атрибуты {sorted(attr_models) or '—'}")
            if extra_detectors:
                active_detector = extra_detectors[0]
            if extra_embedders:
                active_embedder = extra_embedders[0]
        if active_detector is None and (STAGE_DETECT in stage_list or STAGE_VIDEO in stage_list):
            choice = create_detector(detector_choice, cfg, download=download_models, log=log)
            active_detector, detector_message = choice.detector, choice.message
            note(detector_message)
        if active_embedder is None and STAGE_EMBED in stage_list and not identity_wait:
            made = create_embedder(cfg, download=download_models, log=log)
            active_embedder, embedder_message = made.embedder, made.message
            note(embedder_message)
        summary["detector"] = getattr(active_detector, "name", None)
        summary["embedder"] = getattr(active_embedder, "name", None)
        # высота лица (D-078): MediaPipe — на этапе поиска лиц и для лиц, разобранных раньше
        meter = height_meter
        if meter is None and use_zoo and any(st in stage_list for st in (STAGE_DETECT, STAGE_VIDEO,
                                                                          STAGE_ATTRIBUTES)):
            meter = face_height.Meter.create(log=log)
        activity_log("analysis_start", analysis_path, ",".join(stage_list))
        db = initialize_analysis_database(analysis_path)
        try:
            queue = JobQueue(
                db,
                lease_seconds=cfg.lease_seconds,
                max_attempts=cfg.max_attempts,
                retry_base_seconds=cfg.retry_base_seconds,
                retry_max_seconds=cfg.retry_max_seconds,
                now=now,
            )
            if use_lock:
                released = queue.release_orphaned_leases()
                if released:
                    note(f"осиротевших заданий после прошлого запуска: {released}")
            with db.transaction():
                completeness.scrub_secrets(db, now())  # ключ сервиса фона из прежних отпечатков
                closed = close_stuck_pending(db, now())
            if closed:
                note(f"снимки с найденными лицами, навсегда «ждавшие анализа», закрыты: {closed}")
            if retry_failed_hours:
                retried = queue.retry_exhausted(now() - float(retry_failed_hours) * 3600.0)
                if retried:
                    note(f"задания, у которых кончились попытки: ещё одна попытка для {retried}")
            if STAGE_ATTRIBUTES in stage_list:
                # базы, разобранные до фильтра ложных лиц: отсеять по сохранённым данным
                refiltered = Pipeline(db, cfg, queue, data_dir=dataset_root, now=now,
                                      log=log).refilter_false_faces()
                if refiltered:
                    note(f"ложные лица (not_face) по сохранённым данным: {refiltered}")
                requeued = Pipeline(db, cfg, queue, data_dir=dataset_root, now=now,
                                    log=log).refilter_low_quality()
                if requeued:
                    note(f"порог качества лица: пересчитать годность на {requeued} картинках")
                # лица, разобранные до D-078: высота от линии волос до подбородка — до пересчёта отбора
                measured = face_height.backfill(db, dataset_root, meter, log=log)
                if measured["faces"]:
                    note(f"высота лица: измерено {measured['faces']} лиц (по точкам {measured['mesh']}, "
                         f"по рамке {measured['box']})")
                from . import strict

                strict_changes = strict.refilter(db, cfg, queue, now())
                strict_changes.pop("frames", 0)  # досчитанная высота кадра сама по себе отбор не меняет
                if any(strict_changes.values()):
                    note(f"строгий отбор (кадр лица от {cfg.min_face_frame_px} px, паспорт, живое лицо): "
                         f"в отказ мелких {strict_changes['too_small']}, возвращено {strict_changes['returned']}, "
                         f"пересчитать годность на {strict_changes['requeued']} картинках")
                rechecked = multimodel.recheck_detection_flags(db, now=now())
                if rechecked:
                    note(f"флаги детекции по прежним правилам закрыты: {rechecked}")
            with db.transaction():
                retuned = multimodel.retune_optional_flags(db, cfg)
            if retuned:
                note(f"вопросы, которые модели решают сами (пол, возраст, лицо ли это, поворот): "
                     f"{'необязательными' if cfg.review_optional_auto else 'снова в очереди'} стали {retuned}")
            if STAGE_ATTRIBUTES in stage_list:
                # прозрачные снимки (фон удалён), разобранные на прежней заливке, — досчитать
                measured = alpha.backfill(db, dataset_root, log=log)
                if measured["transparent"]:
                    note(f"прозрачность: у {measured['transparent']} из {measured['measured']} картинок фон удалён")
                with db.transaction():
                    refill = alpha.requeue_stale(db, queue)
                if refill["faces"] or refill["redetect"]:
                    note(f"прозрачность на серой заливке: досчитать модели на {refill['faces']} картинках, "
                         f"детекцию — на {refill['redetect']}")
            tags_cache: list[dict[int, str]] = []

            def iso_tags() -> Optional[dict[int, str]]:
                """Лицо → «+iso», если ему закрываются соседи (D-063): ответ старой версии пересчитать."""
                if not getattr(cfg, "face_isolate_models", True):
                    return None
                if not tags_cache:
                    tags_cache.append(isolate.face_tags(db.query_all, NOT_REAL_FACES))
                return tags_cache[0]

            if STAGE_ATTRIBUTES in stage_list and attr_models and not reanalyze:
                # в профиль добавили модель (или обновили её версию) — досчитать её на старых
                # картинках; уже посчитанные модели пропускаются по версии
                missing = multimodel.images_missing_models(
                    db, {name: m.version for name, m in attr_models.items()}, iso_tags())
                if missing:
                    note(f"новые/обновлённые модели атрибутов: досчитать на {queue.requeue(missing, STAGE_ATTRIBUTES)} картинках")
            flt = pose_filter
            if STAGE_POSE in stage_list and cfg.pose_filter:
                from .pose import store as pose_store
                from .pose.runtime import PoseFilter

                if flt is None:
                    flt = PoseFilter.from_config(cfg, override=pose_backend, log=log)
                    note(f"поза: {flt.source}")
                # базы до этапа позы и смена оценщиков — досчитать позу (пороги — без моделей, ниже)
                missing = pose_store.images_missing_pose(db, flt.version(), iso_tags())
                if missing:
                    note(f"поза головы: досчитать на {queue.requeue(missing, STAGE_POSE)} картинках")
                # пороги и правила решения (конус, наклон, «не уверен», единогласие D-062; F13) — по сохранённым
                # ответам оценщиков, без моделей
                with db.transaction():
                    redecided = pose_store.redecide(db, flt, now())
                    for sha in sorted(redecided):
                        queue.requeue_one(sha, STAGE_QUALITY)
                if redecided:
                    note(f"поза головы: решение по сохранённым ответам сменилось на {len(redecided)} картинках "
                         f"(пороги и правила: {flt.rules_key()})")
            stage_embedders = list(extra_embedders) or ([active_embedder] if active_embedder is not None else [])
            if STAGE_EMBED in stage_list and stage_embedders and not reanalyze and not identity_wait:
                # в профиль добавили эмбеддер — досчитать его векторы на старых лицах (D-069);
                # основной вектор и векторы, что уже есть, не пересчитываются
                missing = multimodel.missing_embeddings(db, [e.name for e in stage_embedders])
                shas = sorted({sha for faces in missing.values() for _, sha in faces})
                if shas:
                    note(f"векторы лиц новых моделей: досчитать на {queue.requeue(shas, STAGE_EMBED)} картинках")
            if STAGE_CLUSTER in stage_list and not reanalyze and not identity_wait:
                # годные лица с вектором, но без персоны (стали годными после кластеризации снимка, ревью 4.12
                # п. 10) — этап персон по их снимкам заново; проверка полноты показывает их же
                from .completeness import eligible_without_person

                loose = sorted({sha for _, sha in eligible_without_person(db, cfg.cluster_embedder)})
                if loose:
                    note(f"годные лица без персоны: в персоны снова {queue.requeue(loose, STAGE_CLUSTER)} картинок")
                # негодные лица, оставшиеся в персонах (причина сменилась мимо этапа качества) — убрать (F1)
                if clustering.membership_problems(db, cfg.cluster_embedder)["ineligible_in_persons"]:
                    with db.transaction():
                        members = [int(r["face_id"]) for r in db.query_all("SELECT face_id FROM face_person")]
                        gone = clustering.sync_eligibility(db, members, now(), model=cfg.cluster_embedder)
                        clustering.update_best_shots(db, now())
                    note(f"негодные лица убраны из персон: {len(gone['detached'])}")  # type: ignore[arg-type]
            if reanalyze:
                # пересчитать этап заново; ответы моделей — новой строкой (версия модели),
                # ручные метки и решения не трогаются никогда
                for stage in stage_list:
                    if stage in (STAGE_ATTRIBUTES, STAGE_QUALITY):
                        note(f"reanalyze {stage}: в очередь снова {queue.requeue_stage(stage)} заданий")
            pipeline = Pipeline(
                db,
                cfg,
                queue,
                data_dir=dataset_root,
                detector=active_detector,
                embedder=active_embedder,
                detector_message=detector_message,
                embedder_message=embedder_message,
                now=now,
                log=log,
                detectors=extra_detectors or None,
                embedders=extra_embedders or None,
                attribute_models=attr_models,
                force_models=force_models,
                pose_filter=flt,
                height_meter=meter,
                identity_wait=identity_wait,
                gate=gate,
                redetect=redetect,
            )
            if redetect and STAGE_DETECT in stage_list and pipeline.detector is not None:
                from . import redetect as redetect_mod

                again = redetect_mod.requeue(db, queue, redetect_mod.current_version(pipeline.detectors),
                                             limit=limit)
                note(f"redetect: поиск лиц текущими детекторами заново на {again} картинках "
                     "(ручные лица и метки остаются)")
            if any(st in stage_list for st in (STAGE_VIDEO, STAGE_PREFILTER, STAGE_DETECT, STAGE_QUALITY,
                                                 STAGE_EMBED)) and not os.path.isdir(dataset_root):
                raise DataDirMissing(
                    f"нет каталога датасета {os.path.abspath(dataset_root)}: проверьте "
                    "PHOTO_PARSER_DATA_DIR — иначе все картинки отбраковались бы как missing_file"
                )
            if STAGE_PREFILTER in stage_list and limit is None and not reanalyze:
                # фото меньше минимального размера (настройки min_image_width / min_image_height) — в карантин
                # до разбора: владелец их не хранит (задача F2 от владельца, 4.12)
                summary["small_photos"] = _quarantine_small(db, collector_path, dataset_root, now, log)
            if STAGE_PREFILTER in stage_list:
                summary["sync"] = pipeline.sync(collector_path)
                if "error" in summary["sync"]:
                    note(f"sync пропущен: {summary['sync']['error']}")
                if cfg.phash_threshold >= 0:  # --skip dedup / порог < 0 — поиск дублей выключен
                    summary["photo_dups_revived"] = _photo_dups_recheck(db, queue, dataset_root, now, log)
            do_recluster = recluster
            if identity_wait:
                do_recluster = False  # перекластеризация — только моделью личности
            if STAGE_CLUSTER in stage_list and not do_recluster and not identity_wait:
                # сменился эмбеддер личности (D-064: SFace → ArcFace), порог или пороги вторых моделей
                # (D-NEW): основной вектор — из уже посчитанных, персоны — пересобрать (сети не гоняются)
                reason = clustering.recluster_reason(db, cfg, now=now())
                if reason:
                    note(f"личность: {reason} — персоны пересобираются")
                    do_recluster = True
            for stage in stage_list:
                if stage == STAGE_BEST:
                    continue
                if stage == STAGE_CLUSTER and do_recluster:
                    summary["recluster"] = pipeline.recluster()
                    log(f"[+] recluster: {summary['recluster']}")
                stats = pipeline.run_stage(stage, limit)
                summary["stages"][stage] = stats.as_dict()
                log(f"[+] {stage}: {stats.as_dict()}")
            if do_recluster and STAGE_CLUSTER not in stage_list:
                summary["recluster"] = pipeline.recluster()
                log(f"[+] recluster: {summary['recluster']}")
            if gate is not None:
                gate()  # поиск дублей фото и папки — тоже только когда сбор не идёт
            if STAGE_PREFILTER in stage_list and cfg.photo_dups_auto and cfg.phash_threshold >= 0 and limit is None:
                # полные дубли фото (D-076): после этапов — у лучшей копии уже найдены лица, ручное
                # с худшей переносится на них; идёт сбор — в следующий проход
                summary["photo_dups"] = _photo_dups_merge(db, queue, collector_path, dataset_root, now, log)
            if cfg.auto_delete_no_face and limit is None and not reanalyze:
                # фото без лиц (D-078): анализ закончен, лиц не нашёл — в карантин; идёт сбор — позже
                summary["no_face_deleted"] = _auto_delete_no_face(db, collector_path, dataset_root, now, log)
            if limit is None:
                # «Критерии годных» и «Удаление из базы» владельца (D-088): вердикты по свежим замерам
                summary["criteria"] = _criteria_pass(db, cfg, collector_path, dataset_root, now, log,
                                                     drop=not reanalyze)
            if STAGE_CLUSTER in stage_list or do_recluster:
                from .face_dups import PairSettings, update_pairs

                summary["face_pairs"] = update_pairs(
                    db,
                    PairSettings(k=cfg.face_dup_k, min_similarity=cfg.face_dup_min_similarity,
                                 near_identical_phash=cfg.face_dup_phash,
                                 near_identical_clip=cfg.face_dup_clip,
                                 auto_remove=cfg.face_dup_auto_remove),
                    now=now(), primary=cfg.cluster_embedder, log=log)
            if STAGE_CLUSTER in stage_list or do_recluster:
                # персона с уверенно разным полом — разные люди (D-076, identity_guard)
                from . import identity_guard

                split = identity_guard.split_by_gender(db, now(), model=cfg.cluster_embedder)
                if split["persons"]:
                    summary["identity_split"] = split
                    note(f"персоны с уверенно разным полом разделены: {split['persons']} (лиц {split['faces']})")
            if STAGE_CLUSTER in stage_list or do_recluster:
                # лица одного следа в видео — один человек (D-066): свести в одну персону до выбора лучшего
                tracks = video_tracks.merge_tracks(db, now(), model=cfg.cluster_embedder)
                if tracks["tracks"]:
                    summary["video_tracks"] = tracks
            if STAGE_BEST in stage_list or do_recluster:
                summary["best"] = pipeline.best()
                log(f"[+] best: {summary['best']}")
            if STAGE_CLUSTER in stage_list or STAGE_BEST in stage_list or do_recluster:
                # группы дублей — после выбора лучшего кадра: «один человек — одно лицо» оставляет его
                from .face_groups import rebuild as rebuild_groups

                summary["face_groups"] = rebuild_groups(db, now=now(), auto_remove=cfg.face_dup_auto_remove,
                                                        one_per_person=cfg.person_one_face)
            if STAGE_ATTRIBUTES in stage_list:
                from .autocal import run_if_due

                calibrated = run_if_due(db, cfg, log=log, now=now())
                if calibrated and calibrated.get("calibrated"):
                    summary["auto_calibrate"] = {k: calibrated[k] for k in ("rule_version", "calibrated")}
                # ответы старых версий моделей (есть ответ новее той же модели) — в prediction_archive:
                # раньше только миграцией 009 и вручную (db archive-predictions), копились (D-067)
                from ..db_maintenance import archive_superseded_predictions

                archived = archive_superseded_predictions(db, now=now())
                if archived:
                    summary["archived_predictions"] = archived
                    note(f"устаревшие ответы моделей перенесены в архив: {archived}")
            # подставленные модели (тесты) — без папок; настоящий анализ — всегда
            if cfg.photos_folders and use_zoo and (STAGE_QUALITY in stage_list or STAGE_DETECT in stage_list):
                # папки для человека: все фото, каждое лицо, фото с рамками (только новое)
                from . import folders
                from .config import photos_dir

                try:
                    summary["folders"] = folders.sync(
                        db, data_dir=dataset_root, collector_path=collector_path, out_dir=photos_dir(),
                        crop=folders.CropSettings.from_config(cfg), log=log,
                        bg=_bg_settings(cfg), bg_seconds=FOLDERS_BG_SECONDS)
                    log(f"[+] папки {photos_dir()}: {summary['folders']}")
                except Exception as exc:  # noqa: BLE001 — папки не роняют анализ
                    note(f"папки фото не обновлены: {type(exc).__name__}: {exc}")
            summary["jobs"] = queue.counts()
            row = db.query_one("SELECT COUNT(*) AS n FROM persons WHERE n_faces > 0")
            summary["persons"] = int(row["n"]) if row else 0
            # что посчитано и чем — для проверки полноты (completeness): версии моделей не узнать
            # без их загрузки, поэтому их записывает проход, который их загрузил
            record: dict[str, Any] = {"last_pass": {"at": now(), "stages": stage_list, "full": full_pass}}
            if any(st in stage_list for st in (STAGE_DETECT, STAGE_VIDEO, STAGE_ATTRIBUTES)):
                record["face_height_meter"] = meter is not None  # D-078: есть чем мерить высоту лица
            if STAGE_DETECT in stage_list and pipeline.detector is not None:
                # каким набором детекторов разобраны снимки: «лиц нет» уходит в карантин, только если снимок
                # перепроверен им (F12)
                from .redetect import MANIFEST_KEY, current_version

                record[MANIFEST_KEY] = current_version(pipeline.detectors)
            if STAGE_ATTRIBUTES in stage_list:
                record["attributes"] = {name: m.version for name, m in sorted(pipeline.attribute_models.items())}
                record["attributes_skipped"] = skipped_models["attributes"]
            if STAGE_EMBED in stage_list:
                record["embedders"] = [e.name for e in pipeline.embedders]
                record["embedders_skipped"] = skipped_models["embed"]
            if STAGE_EMBED in stage_list or STAGE_CLUSTER in stage_list:
                # дашборд и проверка полноты: модель личности не загрузилась (с какого времени и почему)
                before = (completeness.read_manifest(db).get("identity_wait") or {})
                record["identity_wait"] = ({"model": cfg.cluster_embedder, "error": identity_wait,
                                            "since": before.get("since") or now(), "at": now()}
                                           if identity_wait else None)
            summary["identity_wait"] = identity_wait or None
            if print_now is not None:
                record["fingerprint"] = print_now
                record["verified_at"] = now()
            with db.transaction():
                completeness.write_manifest(db, record, now())
        finally:
            db.close()

    if use_lock:
        with analysis_lock(lock_path(analysis_path)):
            body()
    else:
        body()
    activity_log(
        "analysis_finish",
        analysis_path,
        json.dumps(
            {k: summary.get(k) for k in ("sync", "persons", "detector", "embedder")},
            ensure_ascii=False,
        ),
        level="ok",
    )
    return summary


def _quarantine_small(db: Database, collector_path: str, data_dir: str, now: Callable[[], float],
                      log: Callable[[str], None]) -> dict[str, Any]:
    """Старт прохода: мелкие фото — в карантин (``housekeeping``). База сбора занята — одна короткая попытка
    отступить, остальное — суточной уборкой или следующим проходом. Ошибка не роняет анализ."""
    from . import housekeeping

    try:
        return housekeeping.quarantine_small(db, collector_path, data_dir=data_dir, now=now(), skip_busy=False,
                                             retries=1, log=log)
    except Exception as exc:  # noqa: BLE001
        log(f"[!] мелкие фото не убраны: {type(exc).__name__}: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"}


def _photo_dups_recheck(db: Database, queue: JobQueue, data_dir: str, now: Callable[[], float],
                        log: Callable[[str], None]) -> int:
    """Почти-дубли по одному dHash, которые по пикселям разные снимки, — снова в анализ (D-076)."""
    from . import photo_dups

    try:
        return photo_dups.recheck_links(db, data_dir=data_dir, now=now, queue=queue, log=log)
    except Exception as exc:  # noqa: BLE001 — проверка дублей не роняет анализ
        log(f"[!] дубли фото: проверка прежних почти-дублей не удалась: {type(exc).__name__}: {exc}")
        return 0


def _bg_settings(cfg: AnalysisConfig) -> Any:
    """Фон «как на паспорт» для папок (D-091); в тестах выключен (PHOTO_PARSER_FACE_BG=0)."""
    from .background import BgSettings

    return BgSettings.from_config(cfg)


def _criteria_pass(db: Database, cfg: AnalysisConfig, collector_path: str, data_dir: str,
                   now: Callable[[], float], log: Callable[[str], None], *, drop: bool) -> dict[str, Any]:
    """Пересчитать вердикты критериев; «Удаление из базы» с галкой «само» — снимки в карантин (идёт сбор — позже)."""
    from . import criteria

    try:
        out: dict[str, Any] = criteria.recompute(db, cfg, collector_path=collector_path, now=now())
        settings = criteria.load()
        if drop and settings["drop"]["enabled"] and settings["drop"]["auto"] and settings["drop"]["values"]:
            from ..locks import any_collecting

            if any_collecting():
                n = len(criteria.drop_candidates(db, collector_path))
                if n:
                    log(f"[*] удаление из базы по критериям: {n} снимков ждут — идёт сбор, удалю после него")
                out["drop_deferred"] = n
            else:
                out["dropped"] = criteria.drop_now(db, collector_path, data_dir=data_dir, now=now(), log=log)
        return out
    except Exception as exc:  # noqa: BLE001 — критерии не роняют проход анализа
        log(f"[!] критерии владельца: {type(exc).__name__}: {exc}")
        return {"error": str(exc)}


def _auto_delete_no_face(db: Database, collector_path: str, data_dir: str, now: Callable[[], float],
                         log: Callable[[str], None]) -> dict[str, Any]:
    """Фото без лиц — в карантин после прохода (D-078); сбой не роняет анализ."""
    from . import photo_base

    try:
        return photo_base.auto_delete_no_face(db, collector_path, data_dir=data_dir, now=now(), log=log)
    except Exception as exc:  # noqa: BLE001 — удаление не роняет анализ; повторится следующим проходом
        log(f"[!] фото без лиц: удаление не удалось: {type(exc).__name__}: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"}


def _photo_dups_merge(db: Database, queue: JobQueue, collector_path: str, data_dir: str,
                      now: Callable[[], float], log: Callable[[str], None]) -> dict[str, Any]:
    """Склейка полных дублей фото после этапов прохода (D-076)."""
    from . import photo_dups

    try:
        return photo_dups.run(db, collector_path, data_dir=data_dir, now=now, queue=queue, log=log).as_dict()
    except Exception as exc:  # noqa: BLE001 — склейка не роняет анализ; файлы и строки — по шагам с откатом
        log(f"[!] дубли фото: склейка не удалась: {type(exc).__name__}: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"}
