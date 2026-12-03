"""Отдельная БД анализа содержимого фото. Коллектор только создаёт пустую схему.

Связь с коллектором — тот же ``image_id``. JOIN: ``ATTACH DATABASE``.
В ``analysis_images.image_id`` допустимы только id из ``database.sqlite:images``.

Миграция 002 добавляет таблицы конвейера лиц (``parser/analysis``):
``analysis_images`` / ``faces`` / ``face_quality`` / ``persons`` /
``face_person`` / ``analysis_jobs``. Заполняет их только этап анализа.
"""

from __future__ import annotations

import os
import time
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

# --- 002: ансамбль моделей, ручная разметка, флаги проверки ------------------------
# Ответы моделей, итог ансамбля и ручные метки хранятся раздельно и никогда не
# перезаписывают друг друга; «действующее» значение — представление
# effective_attributes (ручная метка, если есть, иначе ансамбль).
_ENSEMBLE_SCHEMA = (
    """
    CREATE TABLE face_detections (
        det_id         INTEGER PRIMARY KEY,
        sha256         TEXT    NOT NULL,
        face_id        INTEGER,                -- консенсусное лицо (NULL — не совпало)
        model_name     TEXT    NOT NULL,
        model_version  TEXT    NOT NULL,
        x REAL, y REAL, w REAL, h REAL,
        score          REAL,
        landmarks_json TEXT,
        computed_at    REAL    NOT NULL
    )
    """,
    "CREATE INDEX idx_fdet_sha ON face_detections(sha256, model_name)",
    "CREATE INDEX idx_fdet_face ON face_detections(face_id)",
    """
    CREATE TABLE face_embeddings (
        face_id        INTEGER NOT NULL,
        model_name     TEXT    NOT NULL,
        model_version  TEXT    NOT NULL,
        dim            INTEGER NOT NULL,
        vector         BLOB    NOT NULL,       -- float32, L2-нормирован
        computed_at    REAL    NOT NULL,
        PRIMARY KEY (face_id, model_name, model_version)
    )
    """,
    """
    CREATE TABLE image_embeddings (
        sha256         TEXT    NOT NULL,
        image_id       INTEGER,
        model_name     TEXT    NOT NULL,
        model_version  TEXT    NOT NULL,
        dim            INTEGER NOT NULL,
        vector         BLOB    NOT NULL,
        computed_at    REAL    NOT NULL,
        PRIMARY KEY (sha256, model_name, model_version)
    )
    """,
    """
    CREATE TABLE face_attribute_predictions (
        face_id          INTEGER NOT NULL,
        attribute        TEXT    NOT NULL,
        value            TEXT,
        value_num        REAL,
        confidence       REAL,
        raw_scores_json  TEXT,
        null_reason      TEXT,
        model_name       TEXT    NOT NULL,
        model_version    TEXT    NOT NULL,
        pipeline_version TEXT,
        computed_at      REAL    NOT NULL,
        UNIQUE (face_id, attribute, model_name, model_version)
    )
    """,
    "CREATE INDEX idx_fap_attr ON face_attribute_predictions(attribute, value)",
    "CREATE INDEX idx_fap_model ON face_attribute_predictions(model_name, model_version)",
    """
    CREATE TABLE face_attribute_ensemble (
        face_id                  INTEGER NOT NULL,
        attribute                TEXT    NOT NULL,
        value                    TEXT,
        value_num                REAL,
        confidence               REAL,
        agreement_score          REAL,
        n_models                 INTEGER,
        contributing_models_json TEXT,
        rule_version             TEXT,
        computed_at              REAL    NOT NULL,
        PRIMARY KEY (face_id, attribute)
    )
    """,
    "CREATE INDEX idx_fae_attr ON face_attribute_ensemble(attribute, value)",
    "CREATE INDEX idx_fae_conf ON face_attribute_ensemble(attribute, confidence)",
    # только дописывается; текущая — superseded_by IS NULL; value NULL — «снята»
    """
    CREATE TABLE manual_labels (
        id            INTEGER PRIMARY KEY,
        face_id       INTEGER NOT NULL,
        attribute     TEXT    NOT NULL,
        value         TEXT,
        reviewer      TEXT,
        created_at    REAL    NOT NULL,
        note          TEXT,
        superseded_by INTEGER
    )
    """,
    "CREATE INDEX idx_ml_current ON manual_labels(face_id, attribute) WHERE superseded_by IS NULL",
    "CREATE INDEX idx_ml_attr ON manual_labels(attribute, value) WHERE superseded_by IS NULL",
    """
    CREATE VIEW effective_attributes AS
    SELECT e.face_id, e.attribute,
           CASE WHEN m.value IS NOT NULL THEN m.value ELSE e.value END AS value,
           e.value_num,
           CASE WHEN m.value IS NOT NULL THEN 'manual' ELSE 'model' END AS source,
           CASE WHEN m.value IS NOT NULL THEN 1.0 ELSE e.confidence END AS confidence,
           CASE WHEN m.value IS NOT NULL THEN 1 ELSE 0 END AS manually_verified,
           e.value AS model_value, e.confidence AS model_confidence,
           e.agreement_score, e.n_models, e.rule_version,
           m.reviewer, m.created_at AS labeled_at
      FROM face_attribute_ensemble e
      LEFT JOIN manual_labels m
        ON m.face_id = e.face_id AND m.attribute = e.attribute AND m.superseded_by IS NULL
    UNION ALL
    SELECT m.face_id, m.attribute, m.value, NULL, 'manual', 1.0, 1, NULL, NULL, NULL, NULL, NULL,
           m.reviewer, m.created_at
      FROM manual_labels m
     WHERE m.superseded_by IS NULL AND m.value IS NOT NULL
       AND NOT EXISTS (SELECT 1 FROM face_attribute_ensemble e
                        WHERE e.face_id = m.face_id AND e.attribute = m.attribute)
    """,
    """
    CREATE TABLE review_flags (
        id                INTEGER PRIMARY KEY,
        face_id           INTEGER,
        person_id         INTEGER,
        face_pair_json    TEXT,
        attribute_or_check TEXT   NOT NULL,
        reason            TEXT    NOT NULL,
        severity          REAL    NOT NULL DEFAULT 0.5,
        details_json      TEXT,
        status            TEXT    NOT NULL DEFAULT 'open'
                          CHECK (status IN ('open', 'resolved', 'dismissed')),
        created_at        REAL    NOT NULL,
        resolved_at       REAL,
        resolved_by       TEXT
    )
    """,
    "CREATE INDEX idx_flags_status ON review_flags(status, severity)",
    "CREATE INDEX idx_flags_face ON review_flags(face_id, attribute_or_check, status)",
    "CREATE INDEX idx_flags_person ON review_flags(person_id)",
    # ручные решения по людям — жёсткие ограничения, автоматика их не меняет
    """
    CREATE TABLE manual_person_assignments (
        id INTEGER PRIMARY KEY, face_id INTEGER NOT NULL, person_id INTEGER NOT NULL,
        reviewer TEXT, created_at REAL NOT NULL, superseded_by INTEGER
    )
    """,
    "CREATE INDEX idx_mpa_face ON manual_person_assignments(face_id) WHERE superseded_by IS NULL",
    """
    CREATE TABLE manual_face_constraints (
        id INTEGER PRIMARY KEY, face_a INTEGER NOT NULL, face_b INTEGER NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('same_person', 'different_person')),
        reviewer TEXT, created_at REAL NOT NULL, superseded_by INTEGER
    )
    """,
    "CREATE INDEX idx_mfc_pair ON manual_face_constraints(face_a, face_b) WHERE superseded_by IS NULL",
    """
    CREATE TABLE manual_best_face (
        id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL, face_id INTEGER NOT NULL,
        reviewer TEXT, created_at REAL NOT NULL, superseded_by INTEGER
    )
    """,
    """
    CREATE TABLE manual_relevance (
        id INTEGER PRIMARY KEY, sha256 TEXT NOT NULL, value TEXT NOT NULL,
        reviewer TEXT, created_at REAL NOT NULL, superseded_by INTEGER
    )
    """,
    """
    CREATE TABLE manual_dup_representative (
        id INTEGER PRIMARY KEY, group_sha256 TEXT NOT NULL, sha256 TEXT NOT NULL,
        reviewer TEXT, created_at REAL NOT NULL, superseded_by INTEGER
    )
    """,
    """
    CREATE TABLE ensemble_rules (
        rule_version TEXT PRIMARY KEY, rules_json TEXT NOT NULL,
        source TEXT, created_at REAL NOT NULL
    )
    """,
)

# --- 003: дубли лиц (один человек на нескольких фото) ------------------------------
# Пары-кандидаты считаются не «все со всеми», а ближайшие соседи (в своей персоне и
# по всем лицам — ловит ошибочно разбитых людей). Решения — только дописываются;
# «убрать» = исключить из выгрузки и выбора лучшего, файлы не удаляются никогда.
_FACE_DUPS_SCHEMA = (
    """
    CREATE TABLE face_pairs (
        pair_id         INTEGER PRIMARY KEY,
        face_a          INTEGER NOT NULL,      -- face_a < face_b
        face_b          INTEGER NOT NULL,
        person_a        INTEGER,
        person_b        INTEGER,
        kind            TEXT    NOT NULL,      -- near_identical | same_person | maybe_same
        similarity      REAL,                  -- средний косинус по эмбеддерам
        sims_json       TEXT,                  -- модель → косинус
        models_agree    INTEGER,               -- все эмбеддеры за «тот же человек»
        phash_dist      INTEGER,               -- Хэмминг dHash картинок (NULL — нет)
        clip_image_sim  REAL,                  -- косинус CLIP-эмбеддингов картинок
        quality_a       REAL,
        quality_b       REAL,
        suggestion      TEXT,                  -- keep_a | keep_b | keep_both
        confidence      REAL,
        confident       INTEGER NOT NULL DEFAULT 0,  -- уверенный дубль (один снимок)
        computed_at     REAL    NOT NULL,
        UNIQUE (face_a, face_b)
    )
    """,
    "CREATE INDEX idx_pairs_queue ON face_pairs(confident, similarity)",
    "CREATE INDEX idx_pairs_face_a ON face_pairs(face_a)",
    "CREATE INDEX idx_pairs_face_b ON face_pairs(face_b)",
    "CREATE INDEX idx_pairs_person ON face_pairs(person_a, person_b)",
    """
    CREATE TABLE face_pair_progress (
        face_id     INTEGER PRIMARY KEY,
        model_name  TEXT,
        computed_at REAL NOT NULL
    )
    """,
    # keep_a | keep_b | keep_both | drop_both | not_same_person
    # source = manual | auto (уверенный дубль, face_dup_auto_remove) — откатывается
    """
    CREATE TABLE face_dup_decisions (
        id            INTEGER PRIMARY KEY,
        pair_id       INTEGER NOT NULL,
        face_a        INTEGER NOT NULL,
        face_b        INTEGER NOT NULL,
        decision      TEXT    NOT NULL CHECK (decision IN
                          ('keep_a', 'keep_b', 'keep_both', 'drop_both', 'not_same_person', 'undone')),
        source        TEXT    NOT NULL DEFAULT 'manual' CHECK (source IN ('manual', 'auto')),
        reviewer      TEXT,
        created_at    REAL    NOT NULL,
        superseded_by INTEGER
    )
    """,
    "CREATE INDEX idx_fdd_pair ON face_dup_decisions(pair_id) WHERE superseded_by IS NULL",
    "CREATE INDEX idx_fdd_a ON face_dup_decisions(face_a) WHERE superseded_by IS NULL",
    "CREATE INDEX idx_fdd_b ON face_dup_decisions(face_b) WHERE superseded_by IS NULL",
    # лицо убрано, если по нему есть текущее решение «убрать»
    """
    CREATE VIEW excluded_faces AS
    SELECT face_b AS face_id, decision, source, id AS decision_id FROM face_dup_decisions
     WHERE superseded_by IS NULL AND decision IN ('keep_a', 'drop_both')
    UNION
    SELECT face_a, decision, source, id FROM face_dup_decisions
     WHERE superseded_by IS NULL AND decision IN ('keep_b', 'drop_both')
    """,
)

# --- 004: группы дублей (их бывает не 2, а 3, 10 — серия кадров) -----------------------
# Группа — связная компонента пар-кандидатов; решения пишутся по каждому лицу.
_FACE_GROUPS_SCHEMA = (
    """
    CREATE TABLE face_dup_groups (
        group_key       INTEGER PRIMARY KEY,   -- наименьший face_id группы
        face_ids_json   TEXT    NOT NULL,      -- по убыванию качества
        size            INTEGER NOT NULL,
        persons_json    TEXT,                  -- персоны внутри (больше одной — «один ли человек?»)
        max_similarity  REAL,
        min_similarity  REAL,
        confident       INTEGER NOT NULL DEFAULT 0,  -- все связи: тот же снимок, модели согласны
        suggested_keep  INTEGER,               -- лучшее по качеству
        computed_at     REAL    NOT NULL
    )
    """,
    "CREATE INDEX idx_groups_queue ON face_dup_groups(confident, max_similarity)",
    # keep | drop | undone (отмена — вернуть лицо в очередь); source manual | auto
    """
    CREATE TABLE face_dup_face_decisions (
        id            INTEGER PRIMARY KEY,
        face_id       INTEGER NOT NULL,
        group_key     INTEGER,
        decision      TEXT    NOT NULL CHECK (decision IN ('keep', 'drop', 'undone')),
        source        TEXT    NOT NULL DEFAULT 'manual' CHECK (source IN ('manual', 'auto')),
        reviewer      TEXT,
        created_at    REAL    NOT NULL,
        superseded_by INTEGER
    )
    """,
    "CREATE INDEX idx_fdfd_face ON face_dup_face_decisions(face_id) WHERE superseded_by IS NULL",
    "CREATE INDEX idx_fdfd_group ON face_dup_face_decisions(group_key) WHERE superseded_by IS NULL",
    "DROP VIEW excluded_faces",
    """
    CREATE VIEW excluded_faces AS
    SELECT face_b AS face_id, decision, source, id AS decision_id FROM face_dup_decisions
     WHERE superseded_by IS NULL AND decision IN ('keep_a', 'drop_both')
    UNION
    SELECT face_a, decision, source, id FROM face_dup_decisions
     WHERE superseded_by IS NULL AND decision IN ('keep_b', 'drop_both')
    UNION
    SELECT face_id, decision, source, id FROM face_dup_face_decisions
     WHERE superseded_by IS NULL AND decision = 'drop'
    """,
)

# --- 005: видео — кадры с лицами становятся картинками анализа -------------------------
_VIDEO_SCHEMA = (
    """
    CREATE TABLE analysis_videos (
        sha256        TEXT PRIMARY KEY,
        video_id      INTEGER,
        path          TEXT,
        status        TEXT NOT NULL DEFAULT 'pending'
                      CHECK (status IN ('pending', 'done', 'failed', 'skipped')),
        duration_s    REAL,
        frames_seen   INTEGER,
        frames_kept   INTEGER,
        error         TEXT,
        processed_at  REAL
    )
    """,
    # происхождение картинки анализа: image — из коллектора, video_frame — кадр видео
    "ALTER TABLE analysis_images ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'image'",
    "ALTER TABLE analysis_images ADD COLUMN video_sha256 TEXT",
    "ALTER TABLE analysis_images ADD COLUMN frame_ms INTEGER",
    "CREATE INDEX idx_aimages_video ON analysis_images(video_sha256) WHERE video_sha256 IS NOT NULL",
)

# --- 006: ручные числа (возраст, качество) и учёт калибровок ---------------------------
# Ручная метка числового атрибута хранится текстом ("34"); в effective_attributes её
# значение попадает и в value_num. Ансамбль числового атрибута всегда value = NULL.
_NUMERIC_LABELS_SCHEMA = (
    "DROP VIEW effective_attributes",
    """
    CREATE VIEW effective_attributes AS
    SELECT e.face_id, e.attribute,
           CASE WHEN m.value IS NOT NULL THEN m.value ELSE e.value END AS value,
           CASE WHEN m.value IS NOT NULL AND e.value IS NULL
                THEN (CASE WHEN m.value = 'unable_to_identify' THEN NULL ELSE CAST(m.value AS REAL) END)
                ELSE e.value_num END AS value_num,
           CASE WHEN m.value IS NOT NULL THEN 'manual' ELSE 'model' END AS source,
           CASE WHEN m.value IS NOT NULL THEN 1.0 ELSE e.confidence END AS confidence,
           CASE WHEN m.value IS NOT NULL THEN 1 ELSE 0 END AS manually_verified,
           e.value AS model_value, e.confidence AS model_confidence,
           e.agreement_score, e.n_models, e.rule_version,
           m.reviewer, m.created_at AS labeled_at
      FROM face_attribute_ensemble e
      LEFT JOIN manual_labels m
        ON m.face_id = e.face_id AND m.attribute = e.attribute AND m.superseded_by IS NULL
    UNION ALL
    SELECT m.face_id, m.attribute, m.value, NULL, 'manual', 1.0, 1, NULL, NULL, NULL, NULL, NULL,
           m.reviewer, m.created_at
      FROM manual_labels m
     WHERE m.superseded_by IS NULL AND m.value IS NOT NULL
       AND NOT EXISTS (SELECT 1 FROM face_attribute_ensemble e
                        WHERE e.face_id = m.face_id AND e.attribute = m.attribute)
    """,
    # сколько ручных меток было на момент калибровки — автокалибровка ждёт новых
    "ALTER TABLE ensemble_rules ADD COLUMN labels_at INTEGER",
)

# --- 007: чистка схемы (решение владельца 2026-10-12) ----------------------------------
# image_analysis теряет пустые заготовки первой версии (keep_status, reviewed_at,
# reviewed_by, aesthetic_score, embedding_path); has_person/person_count остаются и
# заполняются анализом. manual_relevance и manual_dup_representative не использовались:
# нерелевантность — manual_labels(relevance), выбор из дублей — face_dup_face_decisions.
_IMAGE_ANALYSIS_V2 = """
    CREATE TABLE image_analysis_v2 (
        image_id        INTEGER PRIMARY KEY,
        reject_reason   TEXT,
        has_person      INTEGER,               -- 1 — на снимке есть годное лицо
        person_count    INTEGER,               -- сколько годных лиц (людей) на снимке
        has_face        INTEGER,
        face_count      INTEGER,
        quality_score   REAL,
        blur_score      REAL,
        metadata_json   TEXT,
        created_at      TEXT    NOT NULL,
        updated_at      TEXT    NOT NULL
    )
"""
_KEPT = ("image_id, reject_reason, has_person, person_count, has_face, face_count, quality_score, "
         "blur_score, metadata_json, created_at, updated_at")


def _schema_cleanup(db: Database) -> None:
    """Копия базы в backups/, затем перестройка image_analysis одной транзакцией.

    Повторный запуск после обрыва безопасен: уже перестроенная таблица не трогается.
    """
    columns = {r["name"] for r in db.query_all("PRAGMA table_info(image_analysis)")}
    if "keep_status" in columns:
        rows = db.query_one("SELECT COUNT(*) AS n FROM image_analysis")
        if rows and rows["n"] and db.path and db.path != ":memory:":
            backups = os.path.join(os.path.dirname(os.path.abspath(db.path)), "backups")
            os.makedirs(backups, exist_ok=True)
            dest = os.path.join(backups, f"{os.path.basename(db.path)}.pre-007.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.bak")
            db.execute("VACUUM INTO ?", (dest,))
        with db.transaction():
            db.execute("DROP TRIGGER IF EXISTS analysis_touch_updated_at")
            db.execute("DROP INDEX IF EXISTS idx_analysis_keep_status")
            db.execute("DROP TABLE IF EXISTS image_analysis_v2")
            db.execute(_IMAGE_ANALYSIS_V2)
            db.execute(f"INSERT INTO image_analysis_v2 ({_KEPT}) SELECT {_KEPT} FROM image_analysis")
            db.execute("DROP TABLE image_analysis")
            db.execute("ALTER TABLE image_analysis_v2 RENAME TO image_analysis")
            for statement in _ANALYSIS_INDEXES[1:]:
                db.execute(statement)
            db.execute(_TOUCH)
    with db.transaction():
        db.execute("DROP TABLE IF EXISTS manual_relevance")
        db.execute("DROP TABLE IF EXISTS manual_dup_representative")


# --- 008: лица, добавленные человеком (модели их не нашли) -------------------------------
# Само лицо — обычная строка faces (detector = 'manual'), здесь — кто и когда добавил/убрал.
_MANUAL_FACES_SCHEMA = (
    """
    CREATE TABLE manual_faces (
        face_id     INTEGER PRIMARY KEY,
        sha256      TEXT    NOT NULL,
        reviewer    TEXT,
        created_at  REAL    NOT NULL,
        removed_at  REAL,
        removed_by  TEXT
    )
    """,
    "CREATE INDEX idx_manual_faces_sha ON manual_faces(sha256)",
)

# --- 009: порядок в данных (этап 5.2 плана улучшений) ---------------------------------
# Открытые флаги уникальны по (лицо, проверка, пара, причина) — дубли закрываются как
# migration:dedupe; ответы старых версий моделей — в prediction_archive; словарь данных
# meta_columns; представления частых связок. Перед изменениями — копия базы.
_V_FACE_FULL = """
    CREATE VIEW IF NOT EXISTS v_face_full AS
    SELECT f.face_id, f.sha256, f.image_id, f.x, f.y, f.w, f.h, f.det_score, f.detector,
           f.reject_reason, f.created_at,
           q.total AS quality, q.yaw, q.pitch, q.roll, q.sharpness_score,
           fp.person_id, fp.similarity, fp.is_best,
           a.path AS image_path, a.width AS image_width, a.height AS image_height, a.source_kind,
           EXISTS (SELECT 1 FROM excluded_faces x WHERE x.face_id = f.face_id) AS excluded,
           EXISTS (SELECT 1 FROM manual_faces m WHERE m.face_id = f.face_id
                    AND m.removed_at IS NULL) AS is_manual_face,
           (SELECT COUNT(*) FROM manual_labels l WHERE l.face_id = f.face_id
                AND l.superseded_by IS NULL AND l.value IS NOT NULL) AS manual_labels
      FROM faces f
      LEFT JOIN face_quality q ON q.face_id = f.face_id
      LEFT JOIN face_person fp ON fp.face_id = f.face_id
      LEFT JOIN analysis_images a ON a.sha256 = f.sha256
"""

_V_CURRENT_MANUAL_LABELS = """
    CREATE VIEW IF NOT EXISTS v_current_manual_labels AS
    SELECT id, face_id, attribute, value, reviewer, created_at, note
      FROM manual_labels
     WHERE superseded_by IS NULL AND value IS NOT NULL
"""


def _data_hygiene(db: Database) -> None:
    """Копия базы, затем все изменения одной транзакцией; повтор после обрыва безопасен."""
    from . import data_dictionary
    from .db.migrations import analyze, pre_migration_backup
    from .db_maintenance import (
        OPEN_FLAGS_UNIQUE_INDEX,
        archive_superseded_predictions,
        dedupe_open_flags,
    )

    pre_migration_backup(db, "pre-009")
    with db.transaction():  # вложенные transaction() шагов — часть этой
        dedupe_open_flags(db)
        db.execute(OPEN_FLAGS_UNIQUE_INDEX)
        db.execute(data_dictionary.META_COLUMNS_SCHEMA)
        db.execute(_V_FACE_FULL)
        db.execute(_V_CURRENT_MANUAL_LABELS)
        archive_superseded_predictions(db)
    data_dictionary.sync_meta_columns(db, data_dictionary.ANALYSIS)
    analyze(db)

# --- 010: дубли по всей базе (``scraper dups``) ----------------------------------------
# Сначала одинаковые снимки — кластерами картинок (sha256 / dHash / CLIP картинок), потом
# лица. Строка image_dup_clusters — на каждую просмотренную картинку (одиночка — кластер
# из себя: её «точные копии» с разных адресов и сайтов тоже видны). Ход — водяные знаки
# в dup_scan_state: каждая порция пишет строки и знак одной транзакцией (обрыв — порция
# заново, не всё). Смена параметров или модели — полный проход.
_DUPS_ALL_SCHEMA = (
    """
    CREATE TABLE image_dup_clusters (
        sha256           TEXT    PRIMARY KEY,
        cluster_id       INTEGER NOT NULL,      -- наименьший rowid analysis_images в кластере
        canonical_sha    TEXT    NOT NULL,      -- самая крупная картинка кластера (w·h)
        evidence         TEXT,                  -- JSON: copies, pages, dhash, clip — лучшая связь
        best_dist        INTEGER,               -- наименьший dHash до другой картинки кластера
        size             INTEGER NOT NULL DEFAULT 1,
        own_domains_json TEXT,                  -- сайты, где найдена сама картинка
        domains_json     TEXT,                  -- сайты всего кластера
        cross_domain     INTEGER NOT NULL DEFAULT 0,  -- кластер встречается больше чем на одном сайте
        computed_at      REAL    NOT NULL
    )
    """,
    "CREATE INDEX idx_idc_cluster ON image_dup_clusters(cluster_id)",
    "CREATE INDEX idx_idc_multi ON image_dup_clusters(cross_domain, size) WHERE size > 1 OR cross_domain = 1",
    """
    CREATE TABLE dup_scan_state (
        method          TEXT    PRIMARY KEY,    -- images | faces
        model_name      TEXT,
        model_version   TEXT,
        params_hash     TEXT    NOT NULL,
        last_face_id    INTEGER NOT NULL DEFAULT 0,
        last_sha_rowid  INTEGER NOT NULL DEFAULT 0,
        pass_started_at REAL,
        pass_done       INTEGER NOT NULL DEFAULT 0,
        stats_json      TEXT,
        updated_at      REAL    NOT NULL
    )
    """,
    "ALTER TABLE face_dup_groups ADD COLUMN domains_json TEXT",
    "ALTER TABLE face_dup_groups ADD COLUMN cross_domain INTEGER NOT NULL DEFAULT 0",
)

# --- 012: дообучение на ручной разметке (analysis/probes.py) ------------------------------
# Признаки лица (эмбеддинг CLIP кропа) — кэш, пересчитывается при смене модели признаков.
# Зонды (линейные модели поверх признаков) — все версии хранятся; внедрена не больше
# одной на атрибут. probe_runs — журнал запусков обучения (метка-водораздел и интервал
# автозапуска). IF NOT EXISTS: probes.ensure_tables создаёт те же таблицы и сама.
_PROBES_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS face_clip_embeddings (
        face_id        INTEGER PRIMARY KEY,
        model_name     TEXT    NOT NULL,
        model_version  TEXT    NOT NULL,
        dim            INTEGER NOT NULL,       -- 0: признаков нет (лицо мало, файла нет)
        vector         BLOB,                   -- float16, L2-нормирован
        created_at     REAL    NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS probe_models (
        id              INTEGER PRIMARY KEY,
        attribute       TEXT    NOT NULL,
        model_name      TEXT    NOT NULL,
        version         TEXT    NOT NULL,
        kind            TEXT    NOT NULL,      -- categorical | numeric
        feature_set     TEXT    NOT NULL,      -- clip | clip+arcface
        feature_version TEXT    NOT NULL,
        n_labels        INTEGER NOT NULL,
        classes_json    TEXT,
        metrics_json    TEXT    NOT NULL,
        weights         BLOB    NOT NULL,      -- npz без pickle
        deployed        INTEGER NOT NULL DEFAULT 0 CHECK (deployed IN (0, 1)),
        reason          TEXT,
        trained_at      REAL    NOT NULL,
        label_watermark INTEGER NOT NULL,      -- max(manual_labels.id) на момент обучения
        UNIQUE (attribute, version)
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_probe_deployed ON probe_models(attribute) WHERE deployed = 1",
    """
    CREATE TABLE IF NOT EXISTS probe_runs (
        id              INTEGER PRIMARY KEY,
        source          TEXT    NOT NULL,      -- manual | auto
        started_at      REAL    NOT NULL,
        finished_at     REAL,
        label_watermark INTEGER NOT NULL,
        status          TEXT    NOT NULL DEFAULT 'running',  -- running | done | partial | failed
        summary_json    TEXT
    )
    """,
)

# --- 013: поза головы (analysis/pose) -------------------------------------------------------
# face_pose — ответ каждого оценщика по лицу (последний прогон фильтра); face_pose_decision —
# итог фильтра «анфас» (конус вокруг оси камеры): keep / reject / uncertain и чем посчитан.
_POSE_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS face_pose (
        face_id     INTEGER NOT NULL,
        backend     TEXT    NOT NULL,
        yaw         REAL,
        pitch       REAL,
        roll        REAL,
        cone        REAL,                  -- угол направления лица к оси камеры, градусы
        confidence  REAL,
        runtime_ms  REAL,
        error       TEXT,
        computed_at REAL    NOT NULL,
        PRIMARY KEY (face_id, backend)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS face_pose_decision (
        face_id        INTEGER PRIMARY KEY,
        filter_version TEXT    NOT NULL,   -- выбор + пороги + оценщики (сменился — пересчёт)
        used           TEXT,               -- чем посчитан итог (оценщик / ансамбль / запасной)
        fallback       INTEGER NOT NULL DEFAULT 0,
        yaw            REAL,
        pitch          REAL,
        roll           REAL,
        cone           REAL,
        spread         REAL,
        confidence     REAL,
        decision       TEXT    NOT NULL CHECK (decision IN ('keep', 'reject', 'uncertain')),
        reason         TEXT,
        computed_at    REAL    NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pose_decision ON face_pose_decision(decision)",
)

# --- 014: прозрачность (снимки с удалённым фоном) --------------------------------------------
# alpha_share — доля прозрачных пикселей (NULL — ещё не измерено; 0 — прозрачности нет);
# alpha_fill — чем залита прозрачность при анализе (NULL — заливать нечего). Метка не
# совпала с текущей (decode.ALPHA_FILL_TAG) — модели на этой картинке досчитываются.
_ALPHA_SCHEMA = (
    "ALTER TABLE analysis_images ADD COLUMN alpha_share REAL",
    "ALTER TABLE analysis_images ADD COLUMN alpha_fill TEXT",
)

# --- 015: выравнивание лица к 0° (pose/level.py) ---------------------------------------------
# measured — наклон головы набок (медиана голосов: линия глаз, наклон по каждому оценщику позы);
# rotated — на сколько повёрнут кроп в data/photos/faces и выгрузке (0 — не поворачивали), note — почему.
_LEVEL_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS face_level (
        face_id     INTEGER PRIMARY KEY,
        measured    REAL,
        votes_json  TEXT,
        rotated     REAL    NOT NULL DEFAULT 0,
        note        TEXT,
        computed_at REAL    NOT NULL
    )
    """,
)

# --- 016: следы лиц в видео — один след = один человек (D-066) ---------------------------------
_VIDEO_TRACKS_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS video_face_tracks (
        video_sha256 TEXT    NOT NULL,
        track_id     INTEGER NOT NULL,
        frame_sha256 TEXT    NOT NULL,
        frame_ms     INTEGER NOT NULL,
        x            REAL    NOT NULL,
        y            REAL    NOT NULL,
        w            REAL    NOT NULL,
        h            REAL    NOT NULL,
        PRIMARY KEY (video_sha256, track_id, frame_sha256)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_vft_frame ON video_face_tracks(frame_sha256)",
)

# --- 017: индексы и время updated_at в формате кода (D-067) -------------------------------------
# idx_faces_good — годные лица (reject_reason IS NULL): поиск, разметка, сводка, фото — их
# единицы процентов, без индекса каждый такой запрос шёл полным проходом faces.
# idx_fap_attr (attribute, value) ни один запрос не использовал; idx_fap_model (model_name,
# model_version) заменён на (model_name, attribute) — так ищут зонды (probes: ответы своей модели
# по атрибуту). Триггер image_analysis — как у сбора (миграция 004): формат clock.stamp, не ISO.
def _touch_stamp_sql() -> str:
    from .db.migrations import STAMP_SQL

    return f"""
    CREATE TRIGGER IF NOT EXISTS analysis_touch_updated_at
    AFTER UPDATE ON image_analysis FOR EACH ROW
    WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE image_analysis
           SET updated_at = strftime({STAMP_SQL}, 'now')
         WHERE image_id = NEW.image_id;
    END
"""


def _017_indexes_time_fix(db: Database) -> None:
    from .db.migrations import analyze, iso_to_stamp_sql, pre_migration_backup

    pre_migration_backup(db, "pre-017")
    with db.transaction():
        db.execute("CREATE INDEX IF NOT EXISTS idx_faces_good ON faces(face_id) WHERE reject_reason IS NULL")
        db.execute("DROP INDEX IF EXISTS idx_fap_attr")
        db.execute("DROP INDEX IF EXISTS idx_fap_model")
        db.execute("CREATE INDEX IF NOT EXISTS idx_fap_model_attr ON face_attribute_predictions(model_name, attribute)")
        db.execute("DROP TRIGGER IF EXISTS analysis_touch_updated_at")
        db.execute(_touch_stamp_sql())
        db.execute(iso_to_stamp_sql("image_analysis", "updated_at"))
    analyze(db)


# --- 018: персоны пары — текущие, а не снимок на момент расчёта (D-067) -------------------------
# face_pairs.person_a/person_b записывались при поиске пар и не обновлялись после перекластеризации,
# слияния персон и ручных переносов: на копии 447 из 479 пар указывали на персоны без лиц, а по ним
# строились «возможно один человек» и «объединить персоны». Колонки удалены (ошибиться о них больше
# нельзя), персоны пары — из face_person при чтении: представление v_face_pairs.
V_FACE_PAIRS = """
    CREATE VIEW IF NOT EXISTS v_face_pairs AS
    SELECT p.pair_id, p.face_a, p.face_b, fa.person_id AS person_a, fb.person_id AS person_b,
           p.kind, p.similarity, p.sims_json, p.models_agree, p.phash_dist, p.clip_image_sim,
           p.quality_a, p.quality_b, p.suggestion, p.confidence, p.confident, p.computed_at
      FROM face_pairs p
      LEFT JOIN face_person fa ON fa.face_id = p.face_a
      LEFT JOIN face_person fb ON fb.face_id = p.face_b
"""


def _columns(db: Database, table: str) -> set[str]:
    return {r["name"] for r in db.query_all(f'PRAGMA table_info("{table}")')}


def _018_face_pairs_live_persons(db: Database) -> None:
    from .db.migrations import pre_migration_backup

    pre_migration_backup(db, "pre-018")
    with db.transaction():
        db.execute("DROP INDEX IF EXISTS idx_pairs_person")
        for column in ("person_a", "person_b"):
            if column in _columns(db, "face_pairs"):
                db.execute(f"ALTER TABLE face_pairs DROP COLUMN {column}")
        db.execute(V_FACE_PAIRS)


# --- 019: вектор лица — только в face_embeddings (D-067) ----------------------------------------
# faces.embedding/embedder/embedder_version/embedding_dim копировали ответ основного эмбеддера из
# face_embeddings (кроме профиля с одним эмбеддером — там вектор жил только в faces). Перед удалением
# такие векторы переносятся в face_embeddings, затем сверка: каждый прежний вектор есть там байт в
# байт, иначе миграция прерывается (копия базы уже в backups/). Модель, которой построены персоны,
# теперь в persons.embedder (по ней видно, что эмбеддер личности сменился и персоны пора пересобрать).
_FACE_EMBEDDING_COPY = ("embedding", "embedder", "embedder_version", "embedding_dim")


def _019_drop_face_embedding_copy(db: Database) -> None:
    from .db.migrations import pre_migration_backup

    pre_migration_backup(db, "pre-019")
    with db.transaction():
        cols = _columns(db, "faces")
        if "embedder" not in _columns(db, "persons"):
            db.execute("ALTER TABLE persons ADD COLUMN embedder TEXT")
        if "embedding" in cols:
            db.execute(
                "INSERT OR IGNORE INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
                "SELECT face_id, COALESCE(embedder, 'legacy'), COALESCE(embedder_version, ''), "
                "COALESCE(embedding_dim, length(embedding) / 4), embedding, COALESCE(created_at, 0) "
                "FROM faces WHERE embedding IS NOT NULL")
            lost = db.query_one(
                "SELECT COUNT(*) AS n FROM faces f WHERE f.embedding IS NOT NULL AND NOT EXISTS ("
                "SELECT 1 FROM face_embeddings e WHERE e.face_id = f.face_id AND e.vector = f.embedding)")
            if lost and int(lost["n"]):
                raise RuntimeError(f"019: у {lost['n']} лиц вектор faces.embedding не совпал с face_embeddings — "
                                   "колонки не удалены, база не тронута (копия в backups/)")
            db.execute(
                "UPDATE persons SET embedder = (SELECT f.embedder FROM face_person fp JOIN faces f "
                "ON f.face_id = fp.face_id WHERE fp.person_id = persons.person_id AND f.embedder IS NOT NULL "
                "GROUP BY f.embedder ORDER BY COUNT(*) DESC, f.embedder LIMIT 1) WHERE embedder IS NULL")
        for column in _FACE_EMBEDDING_COPY:
            if column in cols:
                db.execute(f"ALTER TABLE faces DROP COLUMN {column}")


# --- 020: сводка по картинке — представление, а не таблица (D-067) --------------------------------
# image_analysis целиком выводилась из других таблиц (face_count = analysis_images.face_count,
# quality_score = max(face_quality.total) — совпало на 431 из 431 строк копии) и устаревала
# (person_count — у 2 строк): после правок лиц её никто не пересчитывал. Теперь v_image_summary
# считает то же при чтении. Таблица переименована в image_analysis_legacy (данные целы, код её не
# пишет и не читает); удалить — отдельной миграцией через релиз.
V_IMAGE_SUMMARY = """
    CREATE VIEW IF NOT EXISTS v_image_summary AS
    SELECT a.image_id, a.sha256, a.face_count,
           EXISTS (SELECT 1 FROM faces f WHERE f.sha256 = a.sha256 AND (f.reject_reason IS NULL
                   OR f.reject_reason NOT IN ('duplicate', 'not_photo', 'not_face', 'low_confidence', 'too_small',
                                              'source_deleted', 'manual_removed', 'not_live'))) AS has_face,
           EXISTS (SELECT 1 FROM faces f WHERE f.sha256 = a.sha256 AND f.reject_reason IS NULL) AS has_person,
           (SELECT COUNT(*) FROM faces f WHERE f.sha256 = a.sha256 AND f.reject_reason IS NULL) AS person_count,
           COALESCE((SELECT MAX(q.total) FROM faces f JOIN face_quality q ON q.face_id = f.face_id
                      WHERE f.sha256 = a.sha256 AND f.reject_reason IS NULL),
                    (SELECT MAX(q.total) FROM faces f JOIN face_quality q ON q.face_id = f.face_id
                      WHERE f.sha256 = a.sha256)) AS quality_score,
           (SELECT MAX(q.sharpness) FROM faces f JOIN face_quality q ON q.face_id = f.face_id
             WHERE f.sha256 = a.sha256) AS blur_score,
           a.detector, a.analyzed_at
      FROM analysis_images a
     WHERE a.image_id IS NOT NULL AND a.detector IS NOT NULL
"""


def _020_image_summary_view(db: Database) -> None:
    from .db.migrations import pre_migration_backup

    pre_migration_backup(db, "pre-020")
    with db.transaction():
        db.execute(V_IMAGE_SUMMARY)
        tables = {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "image_analysis" in tables and "image_analysis_legacy" not in tables:
            db.execute("DROP TRIGGER IF EXISTS analysis_touch_updated_at")  # таблицу больше никто не пишет
            db.execute("DROP INDEX IF EXISTS idx_analysis_needs_person")
            db.execute("DROP INDEX IF EXISTS idx_analysis_needs_face")
            db.execute("ALTER TABLE image_analysis RENAME TO image_analysis_legacy")


# --- 021: одна «текущая» строка ручной истории на ключ (D-067) ---------------------------------------
# Прежние неуникальные индексы текущей строки становятся уникальными (имена те же — планы запросов
# прежние); у manual_best_face индекса не было. Код сначала закрывает прежнюю строку, потом вставляет
# новую (analysis/history.py). Нарушения в данных — миграция не идёт (строки ручных таблиц не
# удаляются и не правятся никогда), человек решает сам.
CURRENT_UNIQUE = (
    ("manual_labels", "idx_ml_current", "face_id, attribute"),
    ("face_dup_face_decisions", "idx_fdfd_face", "face_id"),
    ("face_dup_decisions", "idx_fdd_pair", "pair_id"),
    ("manual_person_assignments", "idx_mpa_face", "face_id"),
    ("manual_best_face", "idx_mbf_current", "person_id"),
)


def _021_current_manual_unique(db: Database) -> None:
    from .db.migrations import pre_migration_backup

    clashes = []
    for table, _name, key in CURRENT_UNIQUE:
        row = db.query_one(f"SELECT COUNT(*) AS n FROM (SELECT 1 FROM {table} WHERE superseded_by IS NULL "
                           f"GROUP BY {key} HAVING COUNT(*) > 1)")
        if row and int(row["n"]):
            clashes.append(f"{table}: {row['n']} ключей с несколькими текущими строками")
    if clashes:
        raise RuntimeError("021: " + "; ".join(clashes) + " — ручные таблицы не правлю, база не тронута")
    pre_migration_backup(db, "pre-021")
    with db.transaction():
        for table, name, key in CURRENT_UNIQUE:
            db.execute(f"DROP INDEX IF EXISTS {name}")
            db.execute(f"CREATE UNIQUE INDEX {name} ON {table}({key}) WHERE superseded_by IS NULL")


# --- 022: что посчитал последний проход анализа (D-069, analysis/completeness.py) -------------
# Ключ → JSON: версии моделей, которыми шёл проход (их не узнать без загрузки моделей), отпечаток
# кода, весов и настроек полного прохода. Пишет только процесс анализа; проверка полноты читает.
_STATE_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS analysis_state (
        key        TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
)


# --- 025: полные дубли фото — проверка пар и журнал склеек (D-076, analysis/photo_dups.py) ------------
# Номер с запасом: 023–024 могут занять параллельные ветки (видимость по зонам и др.); при слиянии
# номер может смениться — таблицы создаются IF NOT EXISTS, повтор безопасен.
_PHOTO_DUPS_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS photo_pair_checks (
        sha_a        TEXT NOT NULL,
        sha_b        TEXT NOT NULL,
        algo         TEXT NOT NULL,
        kind         TEXT,
        container    TEXT,
        metrics_json TEXT,
        checked_at   REAL NOT NULL,
        PRIMARY KEY (sha_a, sha_b)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_ppc_kind ON photo_pair_checks(kind) WHERE kind IS NOT NULL",
    """
    CREATE TABLE IF NOT EXISTS photo_merges (
        id                    INTEGER PRIMARY KEY,
        merged_sha            TEXT NOT NULL,
        kept_sha              TEXT NOT NULL,
        kind                  TEXT,
        metrics_json          TEXT,
        kept_image_id         INTEGER,
        merged_image_ids_json TEXT,
        files_json            TEXT,
        pages_json            TEXT,
        quarantine            TEXT,
        labels_moved_json     TEXT,
        status                TEXT NOT NULL CHECK (status IN ('merged', 'skipped')),
        note                  TEXT,
        merged_at             REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pm_kept ON photo_merges(kept_sha)",
    "CREATE INDEX IF NOT EXISTS idx_pm_merged ON photo_merges(merged_sha)",
)


def _025_photo_dups(db: Database) -> None:
    from .db.migrations import pre_migration_backup

    pre_migration_backup(db, "pre-025")
    with db.transaction():
        for sql in _PHOTO_DUPS_SCHEMA:
            db.execute(sql)


# --- 026: высота лица от линии роста волос до подбородка (D-078, analysis/face_height.py) ------------
# NULL — не измерена (лица до D-078 мерит face_height.backfill в начале прохода анализа).
def _026_face_height(db: Database) -> None:
    with db.transaction():
        have = _columns(db, "faces")
        if "face_height_px" not in have:
            db.execute("ALTER TABLE faces ADD COLUMN face_height_px REAL")
        if "face_height_src" not in have:
            db.execute("ALTER TABLE faces ADD COLUMN face_height_src TEXT")


# --- 027: высота кадра кропа лица (D-084, folders.frame_height) — отбор по размеру ----------------------
# NULL — не посчитана (лица до D-084 и добавленные вручную досчитывает strict.refilter в начале прохода).
def _027_frame_height(db: Database) -> None:
    with db.transaction():
        if "frame_height_px" not in _columns(db, "faces"):
            db.execute("ALTER TABLE faces ADD COLUMN frame_height_px REAL")


# --- 028: вердикты лиц по критериям владельца (D-088, analysis/criteria.py) --------------------------------
# good — годно по «Критериям годных»; why — что не прошло; drop — подходит под «Удаление из базы».
# Пересчитываются целиком при смене критериев и после прохода анализа (criteria_key — какие действовали).
def _028_face_verdicts(db: Database) -> None:
    with db.transaction():
        db.execute(
            "CREATE TABLE IF NOT EXISTS face_verdicts ("
            " face_id INTEGER PRIMARY KEY REFERENCES faces(face_id) ON DELETE CASCADE,"
            " good INTEGER NOT NULL, why TEXT, drop_match INTEGER NOT NULL DEFAULT 0,"
            " criteria_key TEXT NOT NULL, computed_at REAL NOT NULL)")


# --- 029: размытие лица в пикселях снимка (D-095, quality.blur_radius_px) -----------------------------------
# NULL — не измерено (лица до D-095: strict.refilter ставит им этап качества, он и меряет).
def _029_blur_px(db: Database) -> None:
    with db.transaction():
        if "blur_px" not in _columns(db, "face_quality"):
            db.execute("ALTER TABLE face_quality ADD COLUMN blur_px REAL")


# Одна начальная схема (история 001–002 свёрнута 2026-10-11). Изменения — новыми
# миграциями в конце, не правкой 001. Сводка по картинке для дашборда — v_image_summary (020).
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
    Migration(2, "002_ensemble_review", _ENSEMBLE_SCHEMA),
    Migration(3, "003_face_duplicates", _FACE_DUPS_SCHEMA),
    Migration(4, "004_face_dup_groups", _FACE_GROUPS_SCHEMA),
    Migration(5, "005_video_frames", _VIDEO_SCHEMA),
    Migration(6, "006_numeric_labels", _NUMERIC_LABELS_SCHEMA),
    Migration(7, "007_schema_cleanup", run=_schema_cleanup),
    Migration(8, "008_manual_faces", _MANUAL_FACES_SCHEMA),
    Migration(9, "009_data_hygiene", run=_data_hygiene),
    Migration(10, "010_dups_all", _DUPS_ALL_SCHEMA),
    Migration(12, "012_attribute_probes", _PROBES_SCHEMA),
    Migration(13, "013_head_pose", _POSE_SCHEMA),
    Migration(14, "014_alpha_cutouts", _ALPHA_SCHEMA),
    Migration(15, "015_face_level", _LEVEL_SCHEMA),
    Migration(16, "016_video_face_tracks", _VIDEO_TRACKS_SCHEMA),
    Migration(17, "017_indexes_time_fix", run=_017_indexes_time_fix),
    Migration(18, "018_face_pairs_live_persons", run=_018_face_pairs_live_persons),
    Migration(19, "019_drop_face_embedding_copy", run=_019_drop_face_embedding_copy),
    Migration(20, "020_image_summary_view", run=_020_image_summary_view),
    Migration(21, "021_current_manual_unique", run=_021_current_manual_unique),
    Migration(22, "022_analysis_state", _STATE_SCHEMA),
    Migration(25, "025_photo_dups", run=_025_photo_dups),
    Migration(26, "026_face_height", run=_026_face_height),
    Migration(27, "027_frame_height", run=_027_frame_height),
    Migration(28, "028_face_verdicts", run=_028_face_verdicts),
    Migration(29, "029_blur_px", run=_029_blur_px),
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
    """id из analysis.analysis_images, которых нет в collector.images (только чтение)."""
    db = Database(collector_path, read_only=True)
    try:
        db.execute(
            "ATTACH DATABASE ? AS analysis_src",
            (os.path.abspath(analysis_path),),
        )
        try:
            rows = db.query_all(
                """
                SELECT a.image_id AS image_id
                  FROM analysis_src.analysis_images AS a
                  LEFT JOIN images AS i ON i.image_id = a.image_id
                 WHERE a.image_id IS NOT NULL AND i.image_id IS NULL
                 ORDER BY a.image_id
                """
            )
            return [int(row["image_id"]) for row in rows]
        finally:
            db.execute("DETACH DATABASE analysis_src")
    finally:
        db.close()


def _analysis_image_ids(path: str) -> list[int]:
    db = Database(path, read_only=True)
    try:
        rows = db.query_all(
            "SELECT image_id FROM analysis_images WHERE image_id IS NOT NULL ORDER BY image_id"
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
        f"[!] базы не совпадают: {analysis_name}:analysis_images содержит "
        f"image_id, которых нет в {collector_name}:images ({len(orphans)})"
    )
    for image_id in orphans:
        where = f"{analysis_name}:analysis_images.image_id={image_id}"
        error = f"нет {collector_name}:images.image_id={image_id}"
        report("analysis_orphan", where, error, quiet=True)
    for image_id in orphans[:_MAX_TERMINAL_ORPHANS]:
        print(
            f"[!] analysis_orphan: {analysis_name}:analysis_images.image_id="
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
    try:
        db = Database(target, read_only=True)  # счётчик главной дашборда: только чтение
    except Exception:  # noqa: BLE001
        return 0
    try:
        # разобранные анализом картинки (сводка — представление, D-067)
        row = db.query_one("SELECT COUNT(*) AS n FROM v_image_summary")
        return int(row["n"]) if row else 0
    except Exception:  # noqa: BLE001 — дашборд не должен падать из-за пустого файла
        return 0
    finally:
        db.close()
