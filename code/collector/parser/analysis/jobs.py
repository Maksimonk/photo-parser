"""Очередь заданий анализа (``analysis_jobs``) — та же семантика, что у очереди сбора.

Задание = (sha256, stage). Жизненный цикл::

    pending ──claim──> in_progress ──start──> (выполняется) ──complete──> done
                           │  └──skip──> skipped (нет модели; вернётся в pending,
                           │                      когда модель появится)
                           └──fail──> failed ──(next_retry_at наступил)──> claim
                                        └── attempts >= max: next_retry_at = NULL, навсегда

* ``enqueue`` — ``INSERT … ON CONFLICT DO NOTHING``: повторная постановка — no-op.
* ``claim`` — один атомарный ``UPDATE … RETURNING``: берёт pending, созревшие
  failed и in_progress с просроченной арендой (процесс убит). attempts НЕ
  трогает: пачка берётся заранее, а выполняется по одному заданию.
* ``start`` — +1 попытка ровно тому заданию, которое сейчас начнётся, отдельным
  автокоммитом до запуска обработчика: смерть процесса посреди задания уже
  засчитана ему, а не соседям по пачке.
* ``complete`` вызывается внутри той же транзакции, что и запись результатов
  этапа: kill между ними невозможен — либо есть и строки, и done, либо ничего.
* Задание, которое раз за разом убивает процесс (OOM на «бомбе»), после
  ``max_attempts`` начатых и брошенных запусков переводится в failed без повтора.
"""

from __future__ import annotations

import os
import random
import socket
import time
import uuid
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Optional

from ..db.connection import Database

JOB_PENDING = "pending"
JOB_IN_PROGRESS = "in_progress"
JOB_DONE = "done"
JOB_FAILED = "failed"
JOB_SKIPPED = "skipped"
JOB_STATUSES = (JOB_PENDING, JOB_IN_PROGRESS, JOB_DONE, JOB_FAILED, JOB_SKIPPED)

# этапы с заданиями на картинку; best — глобальный пересчёт без заданий
STAGE_VIDEO = "video"
STAGE_PREFILTER = "prefilter"
STAGE_DETECT = "detect"
STAGE_POSE = "pose"  # поза головы и фильтр «анфас» (analysis/pose)
STAGE_ATTRIBUTES = "attributes"
STAGE_QUALITY = "quality"
STAGE_EMBED = "embed"
STAGE_CLUSTER = "cluster"
JOB_STAGES = (STAGE_VIDEO, STAGE_PREFILTER, STAGE_DETECT, STAGE_POSE, STAGE_ATTRIBUTES, STAGE_QUALITY,
              STAGE_EMBED, STAGE_CLUSTER)

_MAX_ERROR_LEN = 2000

# префиксы last_error у skipped: по ним понятно, вернуть ли задание в очередь
SKIP_NO_MODEL = "no_model:"
SKIP_DUPLICATE = "duplicate:"


class LeaseLostError(RuntimeError):
    """Аренду задания перехватил другой владелец — результат не записываем."""


@dataclass(frozen=True)
class Job:
    job_id: int
    sha256: str
    stage: str
    attempts: int


def default_owner() -> str:
    """Владелец аренды: хост + pid + случайный хвост (pid переиспользуется)."""
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


class JobQueue:
    def __init__(
        self,
        db: Database,
        *,
        owner: Optional[str] = None,
        lease_seconds: float = 600.0,
        max_attempts: int = 5,
        retry_base_seconds: float = 30.0,
        retry_max_seconds: float = 6 * 3600.0,
        now: Callable[[], float] = time.time,
        jitter: Callable[[], float] = random.random,
    ):
        self.db = db
        self.owner = owner or default_owner()
        self.lease_seconds = float(lease_seconds)
        self.max_attempts = max(1, int(max_attempts))
        self.retry_base_seconds = float(retry_base_seconds)
        self.retry_max_seconds = float(retry_max_seconds)
        self.now = now
        self.jitter = jitter

    # --- постановка ----------------------------------------------------------

    def enqueue(self, sha256: str, stage: str) -> bool:
        """Поставить задание. True — новое, False — уже было (любой статус)."""
        now = self.now()
        cursor = self.db.execute(
            "INSERT INTO analysis_jobs (sha256, stage, status, attempts, created_at, updated_at) "
            "VALUES (?, ?, 'pending', 0, ?, ?) ON CONFLICT(sha256, stage) DO NOTHING",
            (sha256, stage, now, now),
        )
        return (cursor.rowcount or 0) > 0

    def enqueue_many(self, sha256s: Iterable[str], stage: str) -> int:
        now = self.now()
        added = 0
        with self.db.transaction():
            for sha256 in sha256s:
                cursor = self.db.execute(
                    "INSERT INTO analysis_jobs "
                    "(sha256, stage, status, attempts, created_at, updated_at) "
                    "VALUES (?, ?, 'pending', 0, ?, ?) ON CONFLICT(sha256, stage) DO NOTHING",
                    (sha256, stage, now, now),
                )
                added += cursor.rowcount or 0
        return added

    # --- выборка -------------------------------------------------------------

    def reap_exhausted(self, stage: str) -> int:
        """in_progress с просроченной арендой и исчерпанными попытками → failed навсегда.

        attempts растут только в ``start``, поэтому сюда попадает лишь задание,
        которое начинали ``max_attempts`` раз, а не взятое пачкой и не начатое.
        """
        now = self.now()
        cursor = self.db.execute(
            """
            UPDATE analysis_jobs
               SET status = 'failed',
                   last_error = COALESCE(last_error || ' | ', '')
                                || 'аренда истекла: процесс умер на этом задании',
                   next_retry_at = NULL,
                   lease_owner = NULL,
                   lease_expires_at = NULL,
                   updated_at = ?
             WHERE stage = ? AND status = 'in_progress'
               AND lease_expires_at < ? AND attempts >= ?
            """,
            (now, stage, now, self.max_attempts),
        )
        return cursor.rowcount or 0

    def release_orphaned_leases(self) -> int:
        """Сделать чужие аренды просроченными прямо сейчас.

        Вызывать ТОЛЬКО под замком единственного экземпляра (``analysis_lock``):
        раз замок наш, живых чужих процессов анализа нет, и любое in_progress —
        осиротевшее после kill. Без этого повторный запуск ждал бы истечения
        аренды (``lease_seconds``). attempts не трогаем: задание, которое
        снова и снова убивает процесс, получает +1 в ``start`` при каждом
        запуске и всё равно упрётся в max_attempts.
        """
        now = self.now()
        cursor = self.db.execute(
            "UPDATE analysis_jobs SET lease_expires_at = ?, updated_at = ? "
            "WHERE status = 'in_progress' AND (lease_owner IS NULL OR lease_owner != ?) "
            "AND (lease_expires_at IS NULL OR lease_expires_at >= ?)",
            (now - 1.0, now, self.owner, now),
        )
        return cursor.rowcount or 0

    def claim(self, stage: str, limit: int) -> list[Job]:
        """Атомарно взять до ``limit`` заданий этапа в аренду (attempts не меняется)."""
        if limit <= 0:
            return []
        self.reap_exhausted(stage)
        now = self.now()
        rows = self.db.query_all(
            """
            UPDATE analysis_jobs
               SET status = 'in_progress',
                   lease_owner = ?,
                   lease_expires_at = ?,
                   updated_at = ?
             WHERE job_id IN (
                   SELECT job_id FROM analysis_jobs
                    WHERE stage = ?
                      AND (status = 'pending'
                           OR (status = 'failed' AND next_retry_at IS NOT NULL
                               AND next_retry_at <= ? AND attempts < ?)
                           OR (status = 'in_progress' AND lease_expires_at < ?
                               AND attempts < ?))
                    ORDER BY job_id
                    LIMIT ?)
            RETURNING job_id, sha256, stage, attempts
            """,
            (
                self.owner,
                now + self.lease_seconds,
                now,
                stage,
                now,
                self.max_attempts,
                now,
                self.max_attempts,
                int(limit),
            ),
        )
        jobs = [
            Job(int(r["job_id"]), str(r["sha256"]), str(r["stage"]), int(r["attempts"]))
            for r in rows
        ]
        jobs.sort(key=lambda job: job.job_id)
        return jobs

    def start(self, job: Job) -> Job:
        """Задание сейчас начнёт выполняться: +1 попытка. Возвращает Job с новым attempts.

        Вызывать вне транзакции, прямо перед обработчиком: запись уходит
        автокоммитом и переживает SIGKILL посреди задания. Аренда должна быть
        нашей — иначе ``LeaseLostError``.
        """
        rows = self.db.query_all(
            "UPDATE analysis_jobs SET attempts = attempts + 1, updated_at = ? "
            "WHERE job_id = ? AND lease_owner = ? AND status = 'in_progress' "
            "RETURNING attempts",
            (self.now(), job.job_id, self.owner),
        )
        if not rows:
            raise LeaseLostError(
                f"задание {job.job_id} ({job.stage} {job.sha256[:12]}) уже не наше"
            )
        return replace(job, attempts=int(rows[0]["attempts"]))

    # --- завершение ----------------------------------------------------------

    def complete(self, job: Job) -> None:
        """Отметить done. Вызывать внутри транзакции с результатами этапа."""
        self._finish(job, JOB_DONE, None)

    def skip(self, job: Job, reason: str) -> None:
        """Нечем выполнить (нет модели и т.п.) — не ошибка, но и не результат."""
        self._finish(job, JOB_SKIPPED, reason)

    def _finish(self, job: Job, status: str, error: Optional[str]) -> None:
        cursor = self.db.execute(
            """
            UPDATE analysis_jobs
               SET status = ?, last_error = ?, next_retry_at = NULL,
                   lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
             WHERE job_id = ? AND lease_owner = ? AND status = 'in_progress'
            """,
            (status, _clip(error), self.now(), job.job_id, self.owner),
        )
        if not cursor.rowcount:
            raise LeaseLostError(
                f"задание {job.job_id} ({job.stage} {job.sha256[:12]}) уже не наше"
            )

    def backoff_delay(self, attempts: int) -> float:
        """base·2^attempts (с потолком) + случайный сдвиг до base секунд."""
        exponent = min(max(int(attempts), 0), 30)
        delay = min(self.retry_max_seconds, self.retry_base_seconds * (2 ** exponent))
        return delay + self.jitter() * self.retry_base_seconds

    def fail(self, job: Job, error: str) -> Optional[float]:
        """Ошибка задания. Возвращает next_retry_at или None, если попытки кончились."""
        now = self.now()
        if job.attempts >= self.max_attempts:
            next_retry: Optional[float] = None
        else:
            next_retry = now + self.backoff_delay(job.attempts)
        self.db.execute(
            """
            UPDATE analysis_jobs
               SET status = 'failed', last_error = ?, next_retry_at = ?,
                   lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
             WHERE job_id = ? AND lease_owner = ?
            """,
            (_clip(error), next_retry, now, job.job_id, self.owner),
        )
        return next_retry

    def reset_image(self, sha256: str) -> int:
        """Все задания картинки — снова pending с чистым счётчиком (файл вернулся)."""
        cursor = self.db.execute(
            """
            UPDATE analysis_jobs
               SET status = 'pending', attempts = 0, next_retry_at = NULL, last_error = NULL,
                   lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
             WHERE sha256 = ?
            """,
            (self.now(), sha256),
        )
        if not (cursor.rowcount or 0):
            self.enqueue(sha256, "prefilter")
            return 1
        return cursor.rowcount or 0

    def requeue_stage(self, stage: str) -> int:
        """Все завершённые задания этапа — снова в очередь (``reanalyze``)."""
        cursor = self.db.execute(
            "UPDATE analysis_jobs SET status = 'pending', attempts = 0, next_retry_at = NULL, "
            "last_error = NULL, lease_owner = NULL, lease_expires_at = NULL, updated_at = ? "
            "WHERE stage = ? AND status IN ('done', 'skipped', 'failed')",
            (self.now(), stage),
        )
        return cursor.rowcount or 0

    def requeue(self, sha256s: Iterable[str], stage: str) -> int:
        """Эти картинки — снова в очередь этапа (новая модель появилась в профиле)."""
        n = 0
        with self.db.transaction():
            for sha256 in sha256s:
                n += int(self.requeue_one(sha256, stage))
        return n

    def requeue_one(self, sha256: str, stage: str) -> bool:
        """Поставить снова (завершённое — в pending); без своей транзакции."""
        now = self.now()
        cursor = self.db.execute(
            "INSERT INTO analysis_jobs (sha256, stage, status, attempts, created_at, updated_at) "
            "VALUES (?, ?, 'pending', 0, ?, ?) ON CONFLICT(sha256, stage) DO UPDATE SET "
            "status = 'pending', attempts = 0, next_retry_at = NULL, last_error = NULL, "
            "lease_owner = NULL, lease_expires_at = NULL, updated_at = excluded.updated_at "
            "WHERE analysis_jobs.status IN ('done', 'skipped', 'failed')",
            (sha256, stage, now, now))
        return (cursor.rowcount or 0) > 0

    def retry_exhausted(self, older_than: float) -> int:
        """Задания, у которых кончились попытки, — ещё ОДНА попытка, если последняя была раньше ``older_than``.

        Для проверки полноты (D-069): фото могло стать читаемым, модель — появиться. Попытка одна
        (attempts = max − 1), чтобы «бомба», роняющая процесс, не получила снова весь запас; не
        вышло — ``updated_at`` новый, и следующая попытка не раньше, чем через тот же срок.
        """
        now = self.now()
        cursor = self.db.execute(
            "UPDATE analysis_jobs SET next_retry_at = ?, attempts = ?, updated_at = ? "
            "WHERE status = 'failed' AND next_retry_at IS NULL AND updated_at < ?",
            (now, self.max_attempts - 1, now, float(older_than)))
        return cursor.rowcount or 0

    def requeue_skipped(self, stage: str, prefix: str = SKIP_NO_MODEL) -> int:
        """Пропущенные из-за отсутствия модели — снова в pending (модель появилась).

        Пропуски по другим причинам (картинка стала дубликатом) не трогаем:
        их отличает префикс ``last_error``.
        """
        cursor = self.db.execute(
            "UPDATE analysis_jobs SET status = 'pending', last_error = NULL, attempts = 0, "
            "updated_at = ? WHERE stage = ? AND status = 'skipped' "
            "AND substr(last_error, 1, ?) = ?",
            (self.now(), stage, len(prefix), prefix),
        )
        return cursor.rowcount or 0

    # --- сводка --------------------------------------------------------------

    def counts(self, stage: Optional[str] = None) -> dict[str, dict[str, int]]:
        """{stage: {status: n}} — для статистики и CLI."""
        where = "WHERE stage = ?" if stage else ""
        params = (stage,) if stage else ()
        rows = self.db.query_all(
            f"SELECT stage, status, COUNT(*) AS n FROM analysis_jobs {where} "
            "GROUP BY stage, status",
            params,
        )
        result: dict[str, dict[str, int]] = {}
        for row in rows:
            result.setdefault(str(row["stage"]), {})[str(row["status"])] = int(row["n"])
        return result


def _clip(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= _MAX_ERROR_LEN else text[: _MAX_ERROR_LEN - 1] + "…"
