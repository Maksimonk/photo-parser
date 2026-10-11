"""Отдельная БД анализа содержимого фото. Коллектор только создаёт пустую схему.

Связь с коллектором — тот же ``image_id``. JOIN: ``ATTACH DATABASE``.
В ``image_analysis`` допустимы только id из ``database.sqlite:images``.

Миграция 002 добавляет таблицы конвейера лиц (``parser/analysis``):
``analysis_images`` / ``faces`` / ``face_quality`` / ``persons`` /
``face_person`` / ``analysis_jobs``. Заполняет их только этап анализа.
"""

from __future__ import annotations

import os
from typing import Optional

from . import config
from .db.connection import Database
from .db.migrations import Migration, apply_migrations, set_aside_empty_foreign

_ANALYSIS_TABLE = """
    CREATE TABLE IF NOT EXISTS image_analysis (
        image_id        INTEGER PRIMARY KEY,
        keep_status     TEXT    NOT NULL DEFAULT 'unknown'
                        CHECK (keep_status IN ('unknown','keep','review','reject')),
        reject_reason   TEXT,
        reviewed_at     TEXT,
        reviewed_by     TEXT,
        has_person      INTEGER,
        person_count    INTEGER,
        has_face        INTEGER,
        face_count      INTEGER,
        quality_score   REAL,
        blur_score      REAL,
        aesthetic_score REAL,
        embedding_path  TEXT,
        metadata_json   TEXT,
        created_at      TEXT    NOT NULL,
        updated_at      TEXT    NOT NULL
    )
"""

_ANALYSIS_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_analysis_keep_status ON image_analysis(keep_status)",
    "CREATE INDEX IF NOT EXISTS idx_analysis_needs_person ON image_analysis(image_id) "
    "WHERE has_person IS NULL",
    "CREATE INDEX IF NOT EXISTS idx_analysis_needs_face ON image_analysis(image_id) "
    "WHERE has_face IS NULL",
)

_TOUCH = """
    CREATE TRIGGER IF NOT EXISTS analysis_touch_updated_at
    AFTER UPDATE ON image_analysis FOR EACH ROW
    WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE image_analysis
           SET updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
         WHERE image_id = NEW.image_id;
    END
"""

# --- 002: конвейер анализа лиц (parser/analysis) ------------------------------
# Время в новых таблицах — epoch REAL (UTC): сравнения «просрочена ли аренда»
# и бэкофф считаются арифметикой, а не разбором строк.
# Единица работы — уникальное содержимое (sha256), а не URL: одна и та же
# картинка с десяти адресов анализируется один раз.

_ANALYSIS_IMAGES = """
    CREATE TABLE IF NOT EXISTS analysis_images (
        sha256            TEXT    PRIMARY KEY,
        image_id          INTEGER,
        path              TEXT,
        width             INTEGER,
        height            INTEGER,
        decoded           INTEGER,
        phash             TEXT,
        near_dup_of       TEXT,
        status            TEXT    NOT NULL DEFAULT 'pending'
                          CHECK (status IN ('pending','done','rejected')),
        reject_reason     TEXT,
        face_count        INTEGER,
        detector          TEXT,
        detector_version  TEXT,
        analyzed_at       REAL
    )
"""

_FACES = """
    CREATE TABLE IF NOT EXISTS faces (
        face_id           INTEGER PRIMARY KEY AUTOINCREMENT,
        sha256            TEXT    NOT NULL REFERENCES analysis_images(sha256),
        image_id          INTEGER,
        x                 REAL,
        y                 REAL,
        w                 REAL,
        h                 REAL,
        landmarks_json    TEXT,
        det_score         REAL,
        detector          TEXT,
        detector_version  TEXT,
        embedding         BLOB,
        embedder          TEXT,
        embedder_version  TEXT,
        embedding_dim     INTEGER,
        reject_reason     TEXT,
        created_at        REAL
    )
"""

_FACE_QUALITY = """
    CREATE TABLE IF NOT EXISTS face_quality (
        face_id           INTEGER PRIMARY KEY REFERENCES faces(face_id),
        yaw               REAL,
        pitch             REAL,
        roll              REAL,
        pose_score        REAL,
        sharpness         REAL,
        sharpness_score   REAL,
        inter_eye_px      REAL,
        resolution_score  REAL,
        exposure_score    REAL,
        eyes_open_score   REAL,
        occlusion_score   REAL,
        centering_score   REAL,
        total             REAL,
        weights_json      TEXT,
        computed_at       REAL
    )
"""

# best_fallback = 1: у персоны нет ни одного лица без reject_reason,
# лучшим назначено лучшее из забракованных (см. ANALYSIS.md)
_PERSONS = """
    CREATE TABLE IF NOT EXISTS persons (
        person_id         INTEGER PRIMARY KEY AUTOINCREMENT,
        centroid          BLOB,
        n_faces           INTEGER NOT NULL DEFAULT 0,
        best_face_id      INTEGER REFERENCES faces(face_id),
        best_fallback     INTEGER NOT NULL DEFAULT 0,
        created_at        REAL,
        updated_at        REAL
    )
"""

_FACE_PERSON = """
    CREATE TABLE IF NOT EXISTS face_person (
        face_id              INTEGER PRIMARY KEY REFERENCES faces(face_id),
        person_id            INTEGER NOT NULL REFERENCES persons(person_id),
        similarity           REAL,
        is_best              INTEGER NOT NULL DEFAULT 0,
        duplicate_of_person  INTEGER NOT NULL DEFAULT 0,
        assigned_at          REAL
    )
"""

_ANALYSIS_JOBS = """
    CREATE TABLE IF NOT EXISTS analysis_jobs (
        job_id            INTEGER PRIMARY KEY,
        sha256            TEXT    NOT NULL,
        stage             TEXT    NOT NULL,
        status            TEXT    NOT NULL DEFAULT 'pending'
                          CHECK (status IN
                              ('pending','in_progress','done','failed','skipped')),
        attempts          INTEGER NOT NULL DEFAULT 0,
        last_error        TEXT,
        next_retry_at     REAL,
        lease_owner       TEXT,
        lease_expires_at  REAL,
        created_at        REAL,
        updated_at        REAL,
        UNIQUE (sha256, stage)
    )
"""

_FACE_PIPELINE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_aimages_status ON analysis_images(status)",
    "CREATE INDEX IF NOT EXISTS idx_aimages_image_id ON analysis_images(image_id)",
    "CREATE INDEX IF NOT EXISTS idx_aimages_near_dup ON analysis_images(near_dup_of) "
    "WHERE near_dup_of IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_faces_sha256 ON faces(sha256)",
    "CREATE INDEX IF NOT EXISTS idx_faces_image_id ON faces(image_id)",
    "CREATE INDEX IF NOT EXISTS idx_face_quality_total ON face_quality(total)",
    "CREATE INDEX IF NOT EXISTS idx_face_person_person ON face_person(person_id)",
    "CREATE INDEX IF NOT EXISTS idx_face_person_best ON face_person(person_id) "
    "WHERE is_best = 1",
    # выборка очереди: stage + status, порядок по job_id
    "CREATE INDEX IF NOT EXISTS idx_jobs_claim ON analysis_jobs(stage, status, job_id)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_retry ON analysis_jobs(stage, next_retry_at) "
    "WHERE status = 'failed'",
    "CREATE INDEX IF NOT EXISTS idx_jobs_lease ON analysis_jobs(stage, lease_expires_at) "
    "WHERE status = 'in_progress'",
)

# Одна начальная схема (история 001–002 свёрнута 2026-10-11). Изменения — новыми
# миграциями в конце, не правкой 001. image_analysis — сводка по картинке для дашборда.
ANALYSIS_MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        1,
        "001_baseline_2026_10",
        (
            _ANALYSIS_TABLE,
            *_ANALYSIS_INDEXES,
            _TOUCH,
            _ANALYSIS_IMAGES,
            _FACES,
            _FACE_QUALITY,
            _PERSONS,
            _FACE_PERSON,
            _ANALYSIS_JOBS,
            *_FACE_PIPELINE_INDEXES,
        ),
    ),
)


def analysis_db_path() -> str:
    return config.analysis_db_path()


def initialize_analysis_database(
    path: Optional[str] = None, *, verbose: bool = False
) -> Database:
    """Открыть (создав) analysis.sqlite и догнать схему."""
    path = path or analysis_db_path()
    moved = set_aside_empty_foreign(path, ANALYSIS_MIGRATIONS)
    if moved:
        print(f"[db] пустая база анализа старой схемы отложена: {moved} — создаю новую")
    db = Database(path)
    try:
        applied = apply_migrations(db, migrations=ANALYSIS_MIGRATIONS)
    except Exception:
        db.close()
        raise
    if verbose and applied:
        for name in applied:
            print(f"[db] анализ, миграция: {name}")
    return db


def ensure_analysis_database() -> None:
    db = initialize_analysis_database()
    db.close()


_MAX_TERMINAL_ORPHANS = 10


def orphan_analysis_image_ids(
    collector_path: str, analysis_path: str
) -> list[int]:
    """id из analysis.image_analysis, которых нет в collector.images."""
    db = Database(collector_path)
    try:
        db.execute(
            "ATTACH DATABASE ? AS analysis_src",
            (os.path.abspath(analysis_path),),
        )
        try:
            rows = db.query_all(
                """
                SELECT a.image_id AS image_id
                  FROM analysis_src.image_analysis AS a
                  LEFT JOIN images AS i ON i.image_id = a.image_id
                 WHERE i.image_id IS NULL
                 ORDER BY a.image_id
                """
            )
            return [int(row["image_id"]) for row in rows]
        finally:
            db.execute("DETACH DATABASE analysis_src")
    finally:
        db.close()


def _analysis_image_ids(path: str) -> list[int]:
    db = Database(path)
    try:
        rows = db.query_all(
            "SELECT image_id FROM image_analysis ORDER BY image_id"
        )
        return [int(row["image_id"]) for row in rows]
    finally:
        db.close()


def _report_orphans(
    collector_path: str, analysis_path: str, orphans: list[int]
) -> None:
    from .errors import report

    collector_name = os.path.basename(collector_path)
    analysis_name = os.path.basename(analysis_path)
    print(
        f"[!] базы не совпадают: {analysis_name}:image_analysis содержит "
        f"image_id, которых нет в {collector_name}:images ({len(orphans)})"
    )
    for image_id in orphans:
        where = f"{analysis_name}:image_analysis.image_id={image_id}"
        error = f"нет {collector_name}:images.image_id={image_id}"
        report("analysis_orphan", where, error, quiet=True)
    for image_id in orphans[:_MAX_TERMINAL_ORPHANS]:
        print(
            f"[!] analysis_orphan: {analysis_name}:image_analysis.image_id="
            f"{image_id}: нет {collector_name}:images.image_id={image_id}"
        )
    rest = len(orphans) - _MAX_TERMINAL_ORPHANS
    if rest > 0:
        print(f"[!] analysis_orphan: ещё {rest} id — {config.errors_log_path()}")


def check_aligned_with_collector(
    collector_path: Optional[str] = None,
    analysis_path: Optional[str] = None,
) -> list[int]:
    """Сверить анализ с исходником. Сироты не удаляются — только предупреждение."""
    from .errors import report

    collector_path = os.path.abspath(collector_path or config.db_path())
    analysis_path = os.path.abspath(analysis_path or config.analysis_db_path())
    if not os.path.isfile(analysis_path):
        return []
    if not os.path.isfile(collector_path):
        try:
            orphans = _analysis_image_ids(analysis_path)
        except Exception as exc:  # noqa: BLE001
            report(
                "analysis_schema",
                analysis_path,
                f"{type(exc).__name__}: {exc}",
            )
            return []
        if orphans:
            print(f"[!] базы не совпадают: нет файла исходника {collector_path}")
            _report_orphans(collector_path, analysis_path, orphans)
        return orphans
    try:
        orphans = orphan_analysis_image_ids(collector_path, analysis_path)
    except Exception as exc:  # noqa: BLE001
        report(
            "analysis_schema",
            analysis_path,
            f"{type(exc).__name__}: {exc}",
        )
        return []
    if orphans:
        _report_orphans(collector_path, analysis_path, orphans)
    return orphans


def count_rows(path: Optional[str] = None) -> int:
    """Сколько строк в analysis.sqlite прямо сейчас. Файла нет — 0."""
    target = path or analysis_db_path()
    if not os.path.isfile(target):
        return 0
    db = Database(target)
    try:
        row = db.query_one("SELECT COUNT(*) AS n FROM image_analysis")
        return int(row["n"]) if row else 0
    except Exception:  # noqa: BLE001 — дашборд не должен падать из-за пустого файла
        return 0
    finally:
        db.close()
