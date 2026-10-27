"""Очередь заданий анализа: идемпотентная постановка, аренда, бэкофф, лимит попыток."""

from __future__ import annotations

import pytest

from parser.analysis.jobs import (
    SKIP_DUPLICATE,
    SKIP_NO_MODEL,
    JobQueue,
    LeaseLostError,
)
from parser.analysis.lock import AnalysisLockedError, analysis_lock
from parser.analysis_db import initialize_analysis_database


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield db
    db.close()


@pytest.fixture
def clock():
    return Clock()


def make_queue(adb, clock, **kwargs) -> JobQueue:
    params = dict(
        owner="me",
        lease_seconds=60.0,
        max_attempts=3,
        retry_base_seconds=10.0,
        retry_max_seconds=1000.0,
        now=clock,
        jitter=lambda: 0.0,
    )
    params.update(kwargs)
    return JobQueue(adb, **params)


def job_row(adb, job_id):
    return adb.query_one("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,))


def test_enqueue_is_idempotent(adb, clock):
    queue = make_queue(adb, clock)
    assert queue.enqueue("a" * 64, "prefilter") is True
    assert queue.enqueue("a" * 64, "prefilter") is False
    assert queue.enqueue("a" * 64, "detect") is True
    assert queue.enqueue_many(["a" * 64, "b" * 64, "b" * 64], "prefilter") == 1
    rows = adb.query_all("SELECT sha256, stage, status, attempts FROM analysis_jobs ORDER BY job_id")
    assert [(r["sha256"][0], r["stage"], r["status"], r["attempts"]) for r in rows] == [
        ("a", "prefilter", "pending", 0),
        ("a", "detect", "pending", 0),
        ("b", "prefilter", "pending", 0),
    ]


def test_enqueue_does_not_reset_finished_job(adb, clock):
    queue = make_queue(adb, clock)
    queue.enqueue("a" * 64, "prefilter")
    [job] = queue.claim("prefilter", 5)
    with adb.transaction():
        queue.complete(job)
    queue.enqueue("a" * 64, "prefilter")
    assert job_row(adb, job.job_id)["status"] == "done"
    assert queue.claim("prefilter", 5) == []


def test_claim_is_ordered_limited_and_per_stage(adb, clock):
    queue = make_queue(adb, clock)
    for letter in "abcd":
        queue.enqueue(letter * 64, "prefilter")
    queue.enqueue("z" * 64, "detect")
    first = queue.claim("prefilter", 2)
    assert [j.sha256[0] for j in first] == ["a", "b"]
    assert all(j.attempts == 0 for j in first)  # попытку тратит start, а не claim
    second = queue.claim("prefilter", 10)
    assert [j.sha256[0] for j in second] == ["c", "d"]
    assert queue.claim("prefilter", 10) == []
    row = job_row(adb, first[0].job_id)
    assert row["status"] == "in_progress"
    assert row["lease_owner"] == "me"
    assert row["lease_expires_at"] == pytest.approx(clock.t + 60.0)
    assert [j.stage for j in queue.claim("detect", 10)] == ["detect"]


def test_expired_lease_is_reclaimed(adb, clock):
    dead = make_queue(adb, clock, owner="dead")
    dead.enqueue("a" * 64, "detect")
    [job] = dead.claim("detect", 1)
    job = dead.start(job)
    alive = make_queue(adb, clock, owner="alive")
    # аренда ещё действует — чужое задание не берём
    assert alive.claim("detect", 1) == []
    clock.t += 61.0
    [again] = alive.claim("detect", 1)
    assert again.job_id == job.job_id
    assert again.attempts == 1
    again = alive.start(again)
    assert again.attempts == 2
    assert job_row(adb, job.job_id)["lease_owner"] == "alive"
    # старый владелец уже не может отметить done
    with pytest.raises(LeaseLostError):
        with adb.transaction():
            dead.complete(job)
    with adb.transaction():
        alive.complete(again)
    assert job_row(adb, job.job_id)["status"] == "done"


def test_release_orphaned_leases_makes_foreign_jobs_claimable_now(adb, clock):
    dead = make_queue(adb, clock, owner="dead")
    dead.enqueue("a" * 64, "detect")
    [job] = dead.claim("detect", 1)
    dead.start(job)
    alive = make_queue(adb, clock, owner="alive")
    assert alive.release_orphaned_leases() == 1
    [job] = alive.claim("detect", 1)
    assert job.attempts == 1
    assert alive.start(job).attempts == 2


def test_failure_backoff_and_retry(adb, clock):
    queue = make_queue(adb, clock)
    queue.enqueue("a" * 64, "detect")
    [job] = queue.claim("detect", 1)
    job = queue.start(job)
    retry_at = queue.fail(job, "boom")
    # base·2^attempts = 10·2 = 20 с
    assert retry_at == pytest.approx(clock.t + 20.0)
    row = job_row(adb, job.job_id)
    assert row["status"] == "failed"
    assert row["last_error"] == "boom"
    assert row["lease_owner"] is None
    assert queue.claim("detect", 1) == []
    clock.t += 19.0
    assert queue.claim("detect", 1) == []
    clock.t += 1.0
    [job2] = queue.claim("detect", 1)
    job2 = queue.start(job2)
    assert job2.attempts == 2
    retry_at = queue.fail(job2, "boom again")
    assert retry_at == pytest.approx(clock.t + 40.0)


def test_backoff_has_jitter_and_cap(adb, clock):
    queue = make_queue(adb, clock, jitter=lambda: 0.5, retry_max_seconds=100.0)
    assert queue.backoff_delay(1) == pytest.approx(20.0 + 5.0)
    assert queue.backoff_delay(10) == pytest.approx(100.0 + 5.0)


def test_max_attempts_leaves_job_failed_forever(adb, clock):
    queue = make_queue(adb, clock, max_attempts=2)
    queue.enqueue("a" * 64, "detect")
    [job] = queue.claim("detect", 1)
    assert queue.fail(queue.start(job), "1") is not None
    clock.t += 10_000
    [job] = queue.claim("detect", 1)
    job = queue.start(job)
    assert job.attempts == 2
    assert queue.fail(job, "2") is None
    row = job_row(adb, job.job_id)
    assert row["status"] == "failed"
    assert row["next_retry_at"] is None
    clock.t += 10_000_000
    assert queue.claim("detect", 1) == []


def test_job_that_keeps_killing_the_process_is_given_up(adb, clock):
    """Начатое задание бросается (аренда истекает) max_attempts раз → failed без повтора."""
    queue = make_queue(adb, clock, max_attempts=2)
    queue.enqueue("a" * 64, "detect")
    [job] = queue.claim("detect", 1)
    queue.start(job)
    clock.t += 61
    [job] = queue.claim("detect", 1)
    job = queue.start(job)
    assert job.attempts == 2
    clock.t += 61
    assert queue.claim("detect", 1) == []
    row = job_row(adb, job.job_id)
    assert row["status"] == "failed"
    assert row["next_retry_at"] is None
    assert "аренда истекла" in row["last_error"]


def test_skip_and_requeue_only_missing_model(adb, clock):
    queue = make_queue(adb, clock)
    queue.enqueue("a" * 64, "embed")
    queue.enqueue("b" * 64, "embed")
    first, second = queue.claim("embed", 2)
    with adb.transaction():
        queue.skip(first, f"{SKIP_NO_MODEL} нет весов")
        queue.skip(second, f"{SKIP_DUPLICATE} {'c' * 64}")
    assert queue.counts("embed") == {"embed": {"skipped": 2}}
    assert queue.requeue_skipped("embed") == 1
    [job] = queue.claim("embed", 5)
    assert job.sha256 == "a" * 64
    assert job.attempts == 0


def test_counts(adb, clock):
    queue = make_queue(adb, clock)
    queue.enqueue_many(["a" * 64, "b" * 64], "prefilter")
    queue.enqueue("a" * 64, "detect")
    queue.claim("prefilter", 1)
    assert queue.counts() == {
        "prefilter": {"in_progress": 1, "pending": 1},
        "detect": {"pending": 1},
    }


def test_status_check_constraint(adb):
    from parser.db.connection import DatabaseError

    with pytest.raises(DatabaseError):
        adb.execute(
            "INSERT INTO analysis_jobs (sha256, stage, status) VALUES ('x', 'detect', 'weird')"
        )


def test_single_instance_lock(tmp_path):
    path = str(tmp_path / "db" / "analysis.lock")
    with analysis_lock(path):
        with pytest.raises(AnalysisLockedError) as info:
            with analysis_lock(path):
                pass
        assert "анализ уже запущен" in str(info.value)
    # после выхода замок свободен
    with analysis_lock(path):
        pass


def test_only_started_job_spends_an_attempt(adb, clock):
    """Пачка в аренде, процесс раз за разом умирает на первом задании.

    Попытки тратит только начатое задание; невинные соседи по пачке остаются
    с attempts = 0 и не уходят в failed вместе с ним.
    """
    queue = make_queue(adb, clock, max_attempts=2)
    for letter in "abc":
        queue.enqueue(letter * 64, "detect")
    for expected in (1, 2):
        jobs = queue.claim("detect", 3)
        assert [j.sha256[0] for j in jobs] == ["a", "b", "c"]
        assert all(j.attempts == expected - 1 for j in jobs[:1])
        assert all(j.attempts == 0 for j in jobs[1:])
        started = queue.start(jobs[0])  # «убийца» начат, b и c — нет
        assert started.attempts == expected
        assert job_row(adb, jobs[0].job_id)["attempts"] == expected  # сразу в БД
        clock.t += 61  # процесс убит, аренда истекла
    survivors = queue.claim("detect", 3)
    assert [j.sha256[0] for j in survivors] == ["b", "c"]
    assert all(j.attempts == 0 for j in survivors)
    killer = adb.query_one("SELECT * FROM analysis_jobs WHERE sha256 = ?", ("a" * 64,))
    assert killer["status"] == "failed" and killer["next_retry_at"] is None
    assert "аренда истекла" in killer["last_error"]


def test_start_requires_own_lease(adb, clock):
    dead = make_queue(adb, clock, owner="dead")
    dead.enqueue("a" * 64, "detect")
    [job] = dead.claim("detect", 1)
    clock.t += 61
    alive = make_queue(adb, clock, owner="alive")
    [again] = alive.claim("detect", 1)
    with pytest.raises(LeaseLostError):
        dead.start(job)
    assert alive.start(again).attempts == 1
