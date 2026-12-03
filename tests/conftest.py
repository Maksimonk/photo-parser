"""Shared fixtures: every test gets its own dataset root and SQLite file."""

from __future__ import annotations

import io
import os

import pytest

# фото меньше 300 × 300 не собираются (правило владельца для настоящих сайтов) — тестовые картинки
# мелкие: правило выключено на весь сеанс, и в подпроцессах сбора тоже (переменная окружения);
# свои тесты — test_min_image_size, с явными порогами
os.environ["PHOTO_PARSER_MIN_IMAGE_SIZE"] = "0x0"
# запрет сна на время сбора (D-087) — не в тестах: свои тесты — test_keepawake
os.environ["PHOTO_PARSER_KEEP_AWAKE"] = "0"
# фон «как на паспорт» (D-091) — вторая версия кропов, нужны модели MediaPipe: свои тесты — test_background
os.environ["PHOTO_PARSER_FACE_BG"] = "0"

from parser.db import Database, ImageRepository, RunRepository, initialize_database

# Каталог Chromium — до любого теста: анализ (apply_cache_env) подменяет XDG_CACHE_HOME, и на Linux
# Playwright искал бы браузер в ./.cache проекта (D-068). Сначала .venv/ms-playwright, если есть.
from e2e_support import use_local_browsers  # noqa: E402
from parser.browsers import pin as _pin_browsers  # noqa: E402

use_local_browsers()
_pin_browsers()

# Строгие пороги размера (кадр лица 400 px, D-084; высота лица, D-078) — правило владельца для настоящих
# снимков. Тестовые картинки мелкие, и многие модули тестов создают настройки при импорте, поэтому
# правило выключено на весь сеанс заранее (до сбора тестов); свои тесты — test_strict, с явным порогом.
# Автоудаление фото без лиц (D-078) — так же: тесты с картинками без лиц не должны терять файлы;
# свои тесты — test_face_height, с явной настройкой.
import parser.analysis.config as _analysis_config  # noqa: E402

_analysis_config.MIN_FACE_HEIGHT_PX = 0
_analysis_config.MIN_FACE_FRAME_PX = 0
_analysis_config.AUTO_DELETE_NO_FACE = False
# «фото» тестов (analysis_fakes.photo_like) — гладкое поле и зерно, без черт лица: в пикселях снимка оно
# размыто (σ 6…15 px), порог резкости D-095 отсеял бы их все; правило проверяется своими тестами
_analysis_config.MIN_SHARP_HEIGHT_PX = 0


@pytest.fixture(autouse=True)
def _isolated_paths(tmp_path, monkeypatch):
    """Любой тест пишет журналы и БД во временный каталог, а не в ./data проекта.

    ``.env`` разработчика тоже не протекает в тесты: путь подменён на несуществующий.
    Тесты, которым нужен свой датасет, используют фикстуру ``dataset`` (она поверх).
    """
    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", str(tmp_path / "isolated-data"))
    monkeypatch.setenv("PHOTO_PARSER_ENV", str(tmp_path / "absent.env"))
    monkeypatch.delenv("PHOTO_PARSER_CLEAN_PASSWORD_HASH", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_UNATTENDED", raising=False)
    # замок своего сбора записывается в окружение процесса (для воркеров) — между тестами не переносить
    monkeypatch.delenv("PHOTO_PARSER_COLLECTOR_LOCK", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_DASHBOARD_LOCK", raising=False)
    # вежливая пауза между страницами одного домена в тестах не нужна
    monkeypatch.setenv("PHOTO_PARSER_MIN_DOMAIN_DELAY", "0")
    monkeypatch.setenv("PHOTO_PARSER_DASHBOARD", "0")
    # фоновая автокалибровка сайта в тестах не нужна (проверяется явно в test_autocal)
    monkeypatch.setenv("PHOTO_PARSER_AUTOCALIBRATE", "0")
    # фоновая сверка Excel/domains.xlsx дашбордом в тестах не нужна (проверяется в test_domains_file)
    monkeypatch.setenv("PHOTO_PARSER_DOMAINS_FILE", "0")
    # проверка полноты расчёта дашбордом (и запуск досчёта) в тестах не нужна (test_completeness)
    monkeypatch.setenv("PHOTO_PARSER_COMPLETENESS", "0")
    monkeypatch.setenv("PHOTO_PARSER_QUARANTINE", "0")  # автопродолжение после капчи (D-086)
    # фоновый анализ при сборе в тестах не запускается (проверяется в test_analysis_background)
    monkeypatch.setenv("PHOTO_PARSER_BACKGROUND_ANALYSIS", "0")
    # окружение под код (pip, Chromium, веса) и перезапуск на новый код — не в тестах: настоящий pip
    # и сеть не вызываются (свои тесты — test_envsync, с подменой шагов, D-077)
    monkeypatch.setenv("PHOTO_PARSER_AUTO_ENV_SYNC", "0")
    monkeypatch.setenv("PHOTO_PARSER_AUTO_RESTART", "0")
    monkeypatch.setenv("PHOTO_PARSER_UPKEEP", "0")
    # сторож сети в тестах не стучится наружу (свои тесты — в test_netguard с подменой)
    monkeypatch.setenv("PHOTO_PARSER_NETGUARD", "0")
    # маленькая LLM окон согласия в тестах не грузится (свои тесты — test_consent, с подменой модели)
    monkeypatch.setenv("PHOTO_PARSER_CONSENT_LLM", "0")
    # выборы по открытым наборам (configs/*.yaml) — данные, а не логика: тесты от них не зависят
    # (свои тесты — test_attr_bench, test_identity, test_quality_bench, с явными файлами)
    monkeypatch.setenv("PHOTO_PARSER_ATTRIBUTE_WEIGHTS", str(tmp_path / "absent-attribute-weights.yaml"))
    monkeypatch.setenv("PHOTO_PARSER_IDENTITY_THRESHOLDS", str(tmp_path / "absent-identity-thresholds.yaml"))
    monkeypatch.setenv("PHOTO_PARSER_QUALITY_THRESHOLDS", str(tmp_path / "absent-quality-thresholds.yaml"))


def _skip_or_fail(reason: str) -> None:
    """В CI с PHOTO_PARSER_REQUIRE_E2E=1 отсутствие браузера/порта — ошибка, а не пропуск."""
    if os.environ.get("PHOTO_PARSER_REQUIRE_E2E") == "1":
        pytest.fail(f"E2E обязателен, но: {reason}")
    pytest.skip(reason)


@pytest.fixture(autouse=True)
def _offline_robots(monkeypatch):
    """Тесты не ходят в интернет за robots.txt: внешним хостам — «файла нет» (404).

    Локальный сайт-фикстура отдаёт свой robots.txt по-настоящему.
    """
    import parser.robots as robots
    from urllib.parse import urlparse

    real = robots.http_fetch

    def fetch(url: str):
        host = (urlparse(url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            return real(url)
        return 404, ""

    monkeypatch.setattr(robots, "http_fetch", fetch)


@pytest.fixture(scope="session")
def site():
    """Локальный сайт-фикстура на свободном порту (весь сеанс pytest)."""
    from fixture_site import FixtureSite, can_bind_localhost

    if not can_bind_localhost():
        _skip_or_fail("нельзя открыть локальный порт (песочница)")
    server = FixtureSite().start()
    yield server
    server.stop()


@pytest.fixture(scope="session")
def chromium():
    """Пропустить тест, если headless Chromium не запускается в этой среде."""
    from e2e_support import chromium_problem

    problem = chromium_problem()
    if problem:
        _skip_or_fail(problem)
    return True


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """Изолированный корень датасета: прод-база в data/ не задействована."""
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", str(root))
    monkeypatch.delenv("PHOTO_PARSER_DB", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_RAW_ALL", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_BLOCKLIST", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_CAPTCHA", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_SETTINGS", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_ANALYSIS_DB", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_ERRORS", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_CONSOLE", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_ACTIVITY", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_QUEUE", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_DASHBOARD_PORT", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_DASHBOARD_LOCK", raising=False)
    # тесты CLI не должны поднимать HTTP: порт и поток мешают параллельному pytest
    monkeypatch.setenv("PHOTO_PARSER_DASHBOARD", "0")
    return root


@pytest.fixture
def db(dataset) -> Database:
    database = initialize_database()
    yield database
    database.close()


@pytest.fixture
def images(db) -> ImageRepository:
    return ImageRepository(db)


@pytest.fixture
def runs(db) -> RunRepository:
    return RunRepository(db)


def make_png(width: int = 8, height: int = 6, color=(200, 30, 30)) -> bytes:
    """Настоящий PNG, чтобы probe() возвращал реальные width/height."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def future_schema(monkeypatch):
    """Код «знает» ещё одну миграцию (новая колонка runs.test_col) сверх настоящих.

    Переход «старая база → новая схема» (бэкап, сохранность строк, dry-run, отказ
    read-only команд) проверяется так: база создаётся на ``old`` (``upto=old``),
    код видит ``old + 1``. Возвращает (old, new).
    """
    from parser.db import migrations
    from parser import db as db_pkg
    from parser import maintenance

    old = migrations.LATEST_VERSION
    extra = migrations.Migration(
        old + 1, f"{old + 1:03d}_test_column", ("ALTER TABLE runs ADD COLUMN test_col TEXT",)
    )
    monkeypatch.setattr(migrations, "MIGRATIONS", (*migrations.MIGRATIONS, extra))
    for module in (migrations, db_pkg, maintenance):
        monkeypatch.setattr(module, "LATEST_VERSION", old + 1)
    return old, old + 1
