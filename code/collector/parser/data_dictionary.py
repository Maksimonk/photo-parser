"""Словарь данных: что значит каждая колонка обеих баз (источник истины — этот файл).

Таблица ``meta_columns`` в каждой базе — копия этого словаря для людей, которые
открывают SQLite сторонней программой; при расхождении (хэш) она пересеивается
при открытии базы (``sync_meta_columns``). Страница «Базы данных» дашборда читает
словарь прямо отсюда.

Новая колонка или таблица в миграции — сразу строка здесь: тест
``test_data_dictionary_covers_every_column`` падает, если описания нет.

Единицы (``unit``):

* ``epoch`` — секунды Unix, UTC (REAL); на странице показывается как дата UTC;
* ``stamp`` — текст ``дд.мм.гггг ЧЧ:ММ:СС UTC`` (``clock.stamp``), показывается как есть;
* ``json`` — текст JSON; ``blob`` — двоичные данные; ``bool`` — 0/1;
* ``px``, ``bytes``, ``deg``, ``ms``, ``s``, ``0..1`` — как написано.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Optional

COLLECTOR = "collector"
ANALYSIS = "analysis"
DB_KINDS = (COLLECTOR, ANALYSIS)
TABLE_KEY = ""  # строка таблицы в meta_columns: col = ''


@dataclass(frozen=True)
class Col:
    description: str
    unit: Optional[str] = None
    deprecated: bool = False
    note: Optional[str] = None


def _c(description: str, unit: Optional[str] = None, *, dep: bool = False,
       note: Optional[str] = None) -> Col:
    return Col(description, unit, dep, note)


E, S, J, B = "epoch", "stamp", "json", "bool"

# --- database.sqlite (сбор) ---------------------------------------------------------

_COLLECTOR: dict[str, dict[str, Any]] = {
    "schema_migrations": {
        "_": "Учёт применённых миграций схемы (версия в PRAGMA user_version дублирует максимум).",
        "version": _c("Номер миграции"),
        "name": _c("Имя миграции"),
        "applied_at": _c("Когда применена", S),
    },
    "meta_columns": {
        "_": "Словарь данных: описания таблиц и колонок (копия parser/data_dictionary.py).",
        "db": _c("База: collector или analysis"),
        "tbl": _c("Таблица или представление"),
        "col": _c("Колонка (пусто — описание самой таблицы)"),
        "description": _c("Описание по-русски"),
        "unit": _c("Единица/формат: epoch, stamp, json, px, bytes…"),
        "deprecated": _c("1 — колонка устарела, будет удалена отдельной миграцией", B),
        "note": _c("Примечание"),
    },
    "runs": {
        "_": "Прогоны сбора: один запуск scraper — одна строка.",
        "run_id": _c("Номер прогона"),
        "status": _c("running / finished / interrupted / failed"),
        "url": _c("Стартовый адрес (или список)"),
        "all_dir": _c("Каталог, куда сохранялись файлы"),
        "parser_version": _c("Версия парсера"),
        "started_at": _c("Начало прогона", S),
        "finished_at": _c("Конец прогона", S),
        "saved": _c("Сохранено картинок"),
        "skipped_duplicates": _c("Пропущено дублей по содержимому"),
        "skipped_empty": _c("Пропущено пустых/битых ответов"),
        "capture_errors": _c("Ошибок захвата"),
        "pid": _c("PID процесса-владельца"),
        "host": _c("Компьютер, где шёл прогон"),
        "heartbeat_at": _c("Последний «пульс» живого прогона", E),
        "stop_reason": _c("Почему остановлен"),
        "config_json": _c("Настройки прогона", J),
        "stats_json": _c("Итоговая статистика прогона", J),
    },
    "blocked_attempts": {
        "_": "Попытки открыть адрес из списков запретов.",
        "attempt_id": _c("Номер попытки"),
        "run_id": _c("Прогон (runs.run_id)"),
        "url": _c("Адрес"),
        "url_key": _c("Нормализованный адрес (ключ сравнения)"),
        "domain": _c("Домен"),
        "by_domain": _c("Сработал запрет по домену", B),
        "by_url": _c("Сработал запрет по адресу", B),
        "by_pattern": _c("Сработал запрет по шаблону", B),
        "matched_pattern": _c("Какой шаблон сработал"),
        "matched_lines": _c("Строки списка запретов, которые совпали"),
        "parsed_anyway": _c("Всё равно открыт (разрешено вручную)", B),
        "attempted_at": _c("Когда", S),
    },
    "images": {
        "_": "Найденные картинки: одна строка — один адрес картинки (URL).",
        "image_id": _c("Номер картинки"),
        "run_id": _c("Прогон, в котором найдена (runs.run_id)"),
        "source_type": _c("Источник: website и т.п."),
        "domain": _c("Домен сайта (страницы, иначе картинки)"),
        "source_url": _c("Адрес картинки"),
        "source_url_key": _c("Нормализованный адрес картинки (уникален)"),
        "page_url": _c("Страница, где найдена"),
        "page_title": _c("Заголовок страницы"),
        "path": _c("Путь к файлу относительно каталога данных"),
        "format": _c("Формат файла (JPEG, PNG…)"),
        "file_size": _c("Размер файла", "bytes"),
        "width": _c("Ширина", "px"),
        "height": _c("Высота", "px"),
        "sha256": _c("SHA-256 содержимого (image_files.sha256)"),
        "phash": _c("Перцептивный хэш (поиск похожих)"),
        "phash_algo": _c("Алгоритм перцептивного хэша"),
        "duplicate_of": _c("Оригинал с тем же содержимым (images.image_id)"),
        "downloaded_at": _c("Когда скачана", S),
        "download_status": _c("pending / downloading / downloaded / duplicate / failed / skipped / deleted"),
        "download_attempts": _c("Попыток скачать"),
        "http_status": _c("HTTP-код последней попытки"),
        "error": _c("Текст последней ошибки"),
        "alt_text": _c("Атрибут alt"),
        "title": _c("Атрибут title"),
        "caption": _c("Подпись рядом с картинкой (figcaption и т.п.)"),
        "metadata_json": _c("Выжимка EXIF, контекст страницы и сведения ответа: color_mode, etag, "
                            "last_modified, frame_url (до D-067 — свои колонки)", J),
        "created_at": _c("Строка создана", S),
        "updated_at": _c("Строка изменена", S,
                         note="Триггер пишет ISO (2026-10-12T19:38:26Z), код — дд.мм.гггг"),
    },
    "links": {
        "_": "Очередь страниц сайта: что обойти, что обойдено.",
        "link_id": _c("Номер ссылки"),
        "url": _c("Адрес страницы"),
        "source_url": _c("Страница, где ссылка найдена"),
        "status": _c("NULL — ещё не брали; parsing / parsed / failed / blocked / captcha / gone / dead / robots…"),
        "url_key": _c("Нормализованный адрес (уникален)"),
        "domain": _c("Домен"),
        "depth": _c("Глубина от стартовой страницы"),
        "discovered_at": _c("Когда найдена", S),
        "parsed_at": _c("Когда обойдена", S),
        "attempts": _c("Попыток"),
        "last_error": _c("Последняя ошибка"),
        "http_status": _c("HTTP-код"),
        "final_url": _c("Адрес после редиректов"),
        "next_retry_at": _c("Не раньше этого времени повторить", E),
        "lease_owner": _c("Кто взял в работу (аренда)"),
        "lease_expires_at": _c("Аренда истекает", E),
        "last_attempt_at": _c("Последняя попытка", E),
        "last_run_id": _c("Прогон последней попытки (runs.run_id)"),
        "batch_id": _c("Пачка «Собрать по ссылкам»: ваши ссылки и найденное от них в том прогоне",
                       note="Пишется только с run --only-given (галка «Разобрать и прежнюю очередь» снята); "
                            "NULL — ссылка ни в какую такую пачку не попадала"),
    },
    "image_files": {
        "_": "Реестр файлов: один sha256 — один файл на диске (raw_all/<номер фото>.<ext>, D-096).",
        "sha256": _c("SHA-256 содержимого"),
        "path": _c("Путь к файлу относительно каталога данных"),
        "file_size": _c("Размер", "bytes"),
        "width": _c("Ширина", "px"),
        "height": _c("Высота", "px"),
        "format": _c("Формат"),
        "phash": _c("Перцептивный хэш"),
        "phash_algo": _c("Алгоритм хэша"),
        "first_seen_at": _c("Когда файл появился", S),
        "verified_at": _c("Когда последний раз сверен с диском", E),
    },
    "downloads": {
        "_": "Очередь HTTP-загрузчика: картинки из DOM, которые браузер сам не скачал.",
        "download_id": _c("Номер задания"),
        "source_url": _c("Адрес картинки"),
        "source_url_key": _c("Нормализованный адрес (уникален)"),
        "page_url": _c("Страница-источник"),
        "domain": _c("Домен"),
        "kind": _c("Откуда адрес: dom, srcset, css…"),
        "status": _c("pending / in_progress / done / failed / gone / skipped / dead"),
        "attempts": _c("Попыток"),
        "http_status": _c("HTTP-код"),
        "last_error": _c("Последняя ошибка"),
        "next_retry_at": _c("Не раньше этого времени повторить", E),
        "lease_owner": _c("Кто взял в работу"),
        "lease_expires_at": _c("Аренда истекает", E),
        "image_id": _c("Получившаяся картинка (images.image_id)"),
        "sha256": _c("SHA-256 скачанного"),
        "run_id": _c("Прогон (runs.run_id)"),
        "created_at": _c("Создано", E),
        "updated_at": _c("Изменено", E),
    },
    "sites": {
        "_": "Домены: robots.txt, выученный темп, паузы после ошибок, счётчики.",
        "domain": _c("Домен"),
        "base_url": _c("Корневой адрес"),
        "robots_txt": _c("Текст robots.txt"),
        "robots_status": _c("HTTP-код robots.txt"),
        "robots_fetched_at": _c("Когда получен robots.txt", E),
        "crawl_delay": _c("Crawl-delay из robots.txt", "s",
                          note="Заполняется, только если сайт его указал"),
        "delay_s": _c("Текущая пауза между страницами (AIMD)", "s"),
        "max_concurrency": _c("Сколько страниц домена параллельно"),
        "backoff_until": _c("Пауза после 429/503/капчи до", E),
        "last_page_at": _c("Когда последний раз начали или закончили страницу домена (любой воркер)", E,
                           note="Общая отметка воркеров: пауза домена / crawl-delay считается от неё — "
                                "от конца прошлой страницы этого домена"),
        "solo_since": _c("С этого времени на домене одна страница за раз (429/503/капча)", E,
                         note="Действует до конца прогона, начатого раньше этой отметки"),
        "consecutive_errors": _c("Ошибок подряд"),
        "captcha_hits": _c("Сколько раз была капча"),
        "pages_ok": _c("Страниц успешно"),
        "pages_failed": _c("Страниц с ошибкой"),
        "status": _c("active / paused …"),
        "updated_at": _c("Изменено", E),
    },
    "cookies": {
        "_": "Cookies сайтов для браузера сбора — как у настоящего Chrome (parser/cookie_jar.py): "
             "грузятся в браузер на старте, пишутся раз в минуту и при выходе.",
        "name": _c("Имя cookie"),
        "domain": _c("Домен cookie (с точкой — и поддомены)"),
        "path": _c("Путь cookie"),
        "value": _c("Значение (сессионные токены: в логи не выводится)"),
        "expires": _c("Когда истекает; -1 — сессионная (переживает перезапуск сбора)", E,
                      note="Не дальше 400 дней от записи; истёкшие удаляются при записи и на старте"),
        "http_only": _c("Только для HTTP (httpOnly)", B),
        "secure": _c("Только по https", B),
        "same_site": _c("SameSite: Strict / Lax / None"),
        "site": _c("Сайт для пределов: домен без ведущей точки (до 180 на сайт, до 3300 всего)"),
        "created_at": _c("Когда впервые записана", E),
        "last_access": _c("Когда браузер или загрузчик последний раз её брал", E,
                          note="Вытеснение при пределах: сначала не secure, потом давно не нужные"),
        "updated_at": _c("Изменена", E),
    },
    "image_occurrences": {
        "_": "На каких страницах встречалась картинка (одна картинка — много страниц).",
        "image_id": _c("Картинка (images.image_id)"),
        "page_key": _c("Нормализованный адрес страницы"),
        "page_url": _c("Адрес страницы"),
        "run_id": _c("Прогон (runs.run_id)"),
        "first_seen_at": _c("Когда впервые замечена здесь", E),
    },
    "videos": {
        "_": "Скачанные видео (режим кадров): файл videos/<номер видео>.<ext>, одни байты — один файл.",
        "video_id": _c("Номер видео"),
        "source_url": _c("Адрес видео"),
        "source_url_key": _c("Нормализованный адрес (уникален)"),
        "page_url": _c("Страница-источник"),
        "domain": _c("Домен"),
        "sha256": _c("SHA-256 файла"),
        "path": _c("Путь к файлу"),
        "file_size": _c("Размер", "bytes"),
        "content_type": _c("MIME-тип"),
        "run_id": _c("Прогон (runs.run_id)"),
        "created_at": _c("Создано", E),
    },
    "feed_pages": {
        "_": "Ленты (D-097): страницы, которые росли при прокрутке или листались «Показать ещё» / «Далее».",
        "url_key": _c("Ключ страницы (как links.url_key)"),
        "url": _c("Адрес ленты"),
        "reached_end": _c("Прошлый заход дошёл до конца ленты (1) или упёрся в лимит (0)",
                          note="1 — в следующий раз прокрутка остановится, когда пойдёт только уже собранное"),
        "stop_reason": _c("Чем закончилась прокрутка: end — конец ленты, known — дальше уже собрано, "
                          "limit — лимит, left — ушли со страницы"),
        "scrolls": _c("Прокруток в прошлый заход"),
        "new_images": _c("Новых фото в прошлый заход"),
        "visits": _c("Сколько раз лента разбиралась"),
        "updated_at": _c("Последний разбор", E),
    },
    "site_categories": {
        "_": "Категория сайта (D-099): одна из 10 категорий владельца и откуда она взялась.",
        "domain": _c("Домен (как links.domain)"),
        "category": _c("Номер категории 1–10", note="1 гос, 2 образование и наука, 3 СМИ, 4 соцсети и форумы, "
                       "5 видео, 6 фотостоки, 7 коммерция, 8 кино/музыка/театр/спорт, 9 энциклопедии и "
                       "мероприятия, 10 иное"),
        "source": _c("Откуда: manual — вручную, link — метка ссылки, model — локальная модель, rules — правило",
                     note="младший источник старший не перезаписывает: manual > link > model > rules"),
        "confidence": _c("Уверенность модели 0–1 (у model)"),
        "reason": _c("Пояснение: правило, ссылка с меткой, ответ модели"),
        "model": _c("Модель, которая разметила"),
        "updated_at": _c("Когда поставлена", S),
    },
    "link_labels": {
        "_": "Метка категории у ссылки — как её поставили в сбор («адрес #3»).",
        "url_key": _c("Ключ страницы (как links.url_key)"),
        "url": _c("Адрес"),
        "domain": _c("Домен"),
        "category": _c("Номер категории 1–10"),
        "source": _c("Откуда метка (link — строка ввода)"),
        "updated_at": _c("Когда поставлена", S),
    },
    "site_titles": {
        "_": "Заголовки страниц домена (до 8) — по ним модель определяет категорию сайта.",
        "domain": _c("Домен"),
        "title": _c("Заголовок страницы"),
        "seen_at": _c("Когда встречен", S),
    },
    "collector_meta": {
        "_": "Служебные отметки базы сбора: например, версия алгоритма разбора страниц (crawl_algo, D-097).",
        "key": _c("Имя отметки"),
        "value": _c("Значение",
                    note="crawl_algo новее в коде — разобранные страницы один раз ставятся в очередь заново"),
    },
    "v_image_full": {
        "_": "Представление: картинка вместе с её файлом (images ⨝ image_files).",
        "image_id": _c("Номер картинки"),
        "run_id": _c("Прогон"),
        "domain": _c("Домен сайта"),
        "page_url": _c("Страница"),
        "source_url": _c("Адрес картинки"),
        "download_status": _c("Статус скачивания"),
        "duplicate_of": _c("Оригинал (images.image_id)"),
        "sha256": _c("SHA-256 содержимого"),
        "file_path": _c("Путь к файлу (image_files.path)"),
        "file_size": _c("Размер файла", "bytes"),
        "width": _c("Ширина", "px"),
        "height": _c("Высота", "px"),
        "format": _c("Формат"),
        "phash": _c("Перцептивный хэш"),
        "file_first_seen_at": _c("Файл появился", S),
        "file_verified_at": _c("Файл сверен с диском", E),
        "downloaded_at": _c("Скачана", S),
        "created_at": _c("Строка создана", S),
    },
}

# --- analysis.sqlite (анализ лиц) ---------------------------------------------------

_SUPERSEDED = _c("Заменена записью (id), NULL — текущая")

_ANALYSIS: dict[str, dict[str, Any]] = {
    "schema_migrations": _COLLECTOR["schema_migrations"],
    "meta_columns": _COLLECTOR["meta_columns"],
    "image_analysis_legacy": {
        "_": "Прежняя таблица-сводка по картинке (до D-067): код её не пишет и не читает, "
             "удалится миграцией через релиз. Сводка теперь — представление v_image_summary.",
        "image_id": _c("Картинка (database.sqlite: images.image_id)"),
        "reject_reason": _c("Почему картинка отброшена"),
        "has_person": _c("Есть годное лицо", B),
        "person_count": _c("Сколько годных лиц"),
        "has_face": _c("Есть хоть одно лицо", B),
        "face_count": _c("Сколько лиц найдено"),
        "quality_score": _c("Лучшее качество лица", "0..1"),
        "blur_score": _c("Резкость картинки"),
        "metadata_json": _c("Подробности анализа", J),
        "created_at": _c("Создано", S),
        "updated_at": _c("Изменено", S),
    },
    "analysis_images": {
        "_": "Картинки анализа: одна строка — одно содержимое (sha256).",
        "sha256": _c("SHA-256 содержимого"),
        "image_id": _c("Картинка коллектора (images.image_id)"),
        "path": _c("Путь к файлу"),
        "width": _c("Ширина", "px"),
        "height": _c("Высота", "px"),
        "decoded": _c("Файл открылся", B),
        "phash": _c("Перцептивный хэш"),
        "near_dup_of": _c("Почти-дубль этой картинки (sha256)"),
        "status": _c("pending / done / rejected"),
        "reject_reason": _c("Почему отброшена"),
        "face_count": _c("Лиц найдено"),
        "detector": _c("Детектор лиц"),
        "detector_version": _c("Версия детектора"),
        "analyzed_at": _c("Когда проанализирована", E),
        "source_kind": _c("image — фото коллектора, video_frame — кадр видео"),
        "video_sha256": _c("Видео, из которого кадр (analysis_videos.sha256)"),
        "frame_ms": _c("Момент кадра в видео", "ms"),
        "alpha_share": _c("Доля прозрачных пикселей (фон удалён); NULL — не измерено", "0..1"),
        "alpha_fill": _c("Чем залита прозрачность при анализе (gray128); NULL — прозрачности нет"),
    },
    "faces": {
        "_": "Лица (консенсус детекторов или добавленные вручную).",
        "face_id": _c("Номер лица"),
        "sha256": _c("Картинка (analysis_images.sha256)"),
        "image_id": _c("Картинка коллектора (images.image_id)"),
        "x": _c("Рамка: левый край", "px"),
        "y": _c("Рамка: верхний край", "px"),
        "w": _c("Рамка: ширина", "px"),
        "h": _c("Рамка: высота", "px"),
        "landmarks_json": _c("Ключевые точки лица", J),
        "det_score": _c("Уверенность детектора", "0..1"),
        "detector": _c("Детектор (manual — добавлено вручную)"),
        "detector_version": _c("Версия детектора"),
        "reject_reason": _c("Почему лицо негодное (NULL — годное)"),
        "created_at": _c("Создано", E),
        "face_height_px": _c("Высота лица: от линии роста волос до низа подбородка (D-078); NULL — не измерена",
                             "px"),
        "face_height_src": _c("Чем измерена высота лица: mesh — точки MediaPipe, box — рамка × поправка"),
        "frame_height_px": _c("Высота кадра кропа лица на исходном фото (общая рамка детекторов + запас, 3:4; "
                              "D-084) — по ней отбор по размеру; NULL — не посчитана", "px"),
    },
    "face_verdicts": {
        "_": "Вердикт лица по критериям владельца (D-088): «Критерии годных» и «Удаление из базы».",
        "face_id": _c("Лицо (faces.face_id)"),
        "good": _c("1 — годно по «Критериям годных»"),
        "why": _c("Что не прошло (через «; »), пусто — всё прошло"),
        "drop_match": _c("1 — лицо подходит под «Удаление из базы»"),
        "criteria_key": _c("Какие критерии действовали (хэш)"),
        "computed_at": _c("Посчитано", E),
    },
    "face_quality": {
        "_": "Качество лица по составляющим (поза, резкость, разрешение…).",
        "face_id": _c("Лицо (faces.face_id)"),
        "yaw": _c("Поворот головы влево-вправо", "deg"),
        "pitch": _c("Наклон вверх-вниз", "deg"),
        "roll": _c("Наклон к плечу", "deg"),
        "pose_score": _c("Оценка позы", "0..1"),
        "sharpness": _c("Резкость (сырое значение)"),
        "sharpness_score": _c("Оценка резкости", "0..1"),
        "inter_eye_px": _c("Расстояние между глазами", "px"),
        "resolution_score": _c("Оценка разрешения", "0..1"),
        "exposure_score": _c("Оценка экспозиции", "0..1"),
        "eyes_open_score": _c("Глаза открыты", "0..1"),
        "occlusion_score": _c("Лицо не закрыто", "0..1"),
        "centering_score": _c("Лицо в кадре по центру", "0..1"),
        "total": _c("Итоговое качество", "0..1"),
        "weights_json": _c("Веса составляющих", J),
        "computed_at": _c("Посчитано", E),
        "blur_px": _c("Размытие краёв лица в пикселях снимка (σ; резкое ≈ 1,6…2,6)", "px",
                      note="Резкая высота = faces.face_height_px × min(1, 2 / blur_px); ниже min_sharp_height_px — "
                           "blurry (D-095)"),
    },
    "persons": {
        "_": "Люди: кластеры лиц одного человека.",
        "person_id": _c("Номер человека"),
        "centroid": _c("Средний эмбеддинг", "blob"),
        "n_faces": _c("Лиц у человека"),
        "embedder": _c("Модель личности, векторами которой собран человек (face_embeddings.model_name)",
                       note="Сменился cluster_embedder — персоны пересобираются (D-064, D-067)"),
        "best_face_id": _c("Лучшее лицо (faces.face_id)"),
        "best_fallback": _c("1 — годных лиц нет, лучшее выбрано из негодных", B),
        "created_at": _c("Создано", E),
        "updated_at": _c("Изменено", E),
    },
    "face_person": {
        "_": "Какому человеку принадлежит лицо.",
        "face_id": _c("Лицо (faces.face_id)"),
        "person_id": _c("Человек (persons.person_id)"),
        "similarity": _c("Сходство с центром кластера", "0..1"),
        "is_best": _c("Лучшее лицо человека", B),
        "duplicate_of_person": _c("Дубль другого лица этого человека", B),
        "assigned_at": _c("Назначено", E),
    },
    "analysis_jobs": {
        "_": "Очередь этапов анализа по картинкам (sha256 × этап).",
        "job_id": _c("Номер задания"),
        "sha256": _c("Картинка (analysis_images.sha256)"),
        "stage": _c("Этап: video, prefilter, detect, attributes, quality…"),
        "status": _c("pending / in_progress / done / failed / skipped"),
        "attempts": _c("Попыток"),
        "last_error": _c("Последняя ошибка"),
        "next_retry_at": _c("Не раньше этого времени повторить", E),
        "lease_owner": _c("Кто взял в работу"),
        "lease_expires_at": _c("Аренда истекает", E),
        "created_at": _c("Создано", E),
        "updated_at": _c("Изменено", E),
    },
    "face_detections": {
        "_": "Сырые ответы каждого детектора лиц.",
        "det_id": _c("Номер детекции"),
        "sha256": _c("Картинка (analysis_images.sha256)"),
        "face_id": _c("Консенсусное лицо (NULL — не совпало)"),
        "model_name": _c("Модель"),
        "model_version": _c("Версия модели"),
        "x": _c("Рамка: левый край", "px"),
        "y": _c("Рамка: верхний край", "px"),
        "w": _c("Рамка: ширина", "px"),
        "h": _c("Рамка: высота", "px"),
        "score": _c("Уверенность", "0..1"),
        "landmarks_json": _c("Ключевые точки", J),
        "computed_at": _c("Посчитано", E),
    },
    "face_embeddings": {
        "_": "Эмбеддинги лиц по моделям (float32, L2-нормированы).",
        "face_id": _c("Лицо (faces.face_id)"),
        "model_name": _c("Модель"),
        "model_version": _c("Версия модели"),
        "dim": _c("Размерность"),
        "vector": _c("Вектор float32", "blob"),
        "computed_at": _c("Посчитано", E),
    },
    "image_embeddings": {
        "_": "Эмбеддинги картинок целиком (CLIP).",
        "sha256": _c("Картинка (analysis_images.sha256)"),
        "image_id": _c("Картинка коллектора"),
        "model_name": _c("Модель"),
        "model_version": _c("Версия модели"),
        "dim": _c("Размерность"),
        "vector": _c("Вектор float32", "blob"),
        "computed_at": _c("Посчитано", E),
    },
    "face_attribute_predictions": {
        "_": "Ответ каждой модели по каждому атрибуту лица (только текущие версии моделей).",
        "face_id": _c("Лицо (faces.face_id)"),
        "attribute": _c("Атрибут (пол, возраст, очки…)"),
        "value": _c("Ответ модели (класс)"),
        "value_num": _c("Числовой ответ (возраст, качество)"),
        "confidence": _c("Уверенность", "0..1"),
        "raw_scores_json": _c("Вероятности по классам", J),
        "null_reason": _c("Почему ответа нет"),
        "model_name": _c("Модель"),
        "model_version": _c("Версия модели"),
        "pipeline_version": _c("Версия конвейера"),
        "computed_at": _c("Посчитано", E),
    },
    "prediction_archive": {
        "_": "Архив ответов старых версий моделей (вытеснены более новой версией той же модели).",
        "face_id": _c("Лицо (faces.face_id)"),
        "attribute": _c("Атрибут"),
        "value": _c("Ответ модели"),
        "value_num": _c("Числовой ответ"),
        "confidence": _c("Уверенность", "0..1"),
        "raw_scores_json": _c("Вероятности по классам", J),
        "null_reason": _c("Почему ответа нет"),
        "model_name": _c("Модель"),
        "model_version": _c("Старая версия модели"),
        "pipeline_version": _c("Версия конвейера"),
        "computed_at": _c("Когда был посчитан", E),
        "archived_at": _c("Когда перенесён в архив", E),
    },
    "face_attribute_ensemble": {
        "_": "Итог ансамбля моделей по атрибуту лица.",
        "face_id": _c("Лицо (faces.face_id)"),
        "attribute": _c("Атрибут"),
        "value": _c("Итоговый класс (у числовых — NULL)"),
        "value_num": _c("Итоговое число"),
        "confidence": _c("Уверенность", "0..1"),
        "agreement_score": _c("Согласие моделей", "0..1"),
        "n_models": _c("Сколько моделей голосовало"),
        "contributing_models_json": _c("Голоса моделей", J),
        "rule_version": _c("Версия правил ансамбля (ensemble_rules)"),
        "computed_at": _c("Посчитано", E),
    },
    "manual_labels": {
        "_": "Ручные метки атрибутов (только дописываются; текущая — superseded_by IS NULL).",
        "id": _c("Номер метки"),
        "face_id": _c("Лицо (faces.face_id)"),
        "attribute": _c("Атрибут"),
        "value": _c("Значение (NULL — метка снята)"),
        "reviewer": _c("Кто поставил"),
        "created_at": _c("Когда", E),
        "note": _c("Комментарий"),
        "superseded_by": _SUPERSEDED,
    },
    "review_flags": {
        "_": "Флаги «нужна ручная проверка» (не удаляются, закрываются).",
        "id": _c("Номер флага"),
        "face_id": _c("Лицо (faces.face_id)"),
        "person_id": _c("Человек (persons.person_id)"),
        "face_pair_json": _c("Пара лиц [a, b] для проверок пар", J),
        "attribute_or_check": _c("Атрибут или проверка"),
        "reason": _c("Причина"),
        "severity": _c("Важность", "0..1"),
        "details_json": _c("Подробности (текст, голоса моделей)", J),
        "status": _c("open / resolved / dismissed"),
        "created_at": _c("Создан", E),
        "resolved_at": _c("Закрыт", E),
        "resolved_by": _c("Кем закрыт: manual, pipeline:recompute, migration:dedupe…"),
    },
    "manual_person_assignments": {
        "_": "Ручные решения «лицо — этому человеку».",
        "id": _c("Номер решения"),
        "face_id": _c("Лицо"),
        "person_id": _c("Человек"),
        "reviewer": _c("Кто"),
        "created_at": _c("Когда", E),
        "superseded_by": _SUPERSEDED,
    },
    "manual_face_constraints": {
        "_": "Ручные связи пар лиц: один человек / разные люди.",
        "id": _c("Номер решения"),
        "face_a": _c("Лицо A"),
        "face_b": _c("Лицо B"),
        "kind": _c("same_person / different_person"),
        "reviewer": _c("Кто"),
        "created_at": _c("Когда", E),
        "superseded_by": _SUPERSEDED,
    },
    "manual_best_face": {
        "_": "Ручной выбор лучшего лица человека.",
        "id": _c("Номер решения"),
        "person_id": _c("Человек"),
        "face_id": _c("Выбранное лицо"),
        "reviewer": _c("Кто"),
        "created_at": _c("Когда", E),
        "superseded_by": _SUPERSEDED,
    },
    "ensemble_rules": {
        "_": "Версии правил ансамбля (калибровки порогов).",
        "rule_version": _c("Версия правил"),
        "rules_json": _c("Правила", J),
        "source": _c("Откуда: default, autocal…"),
        "created_at": _c("Создано", E),
        "labels_at": _c("Сколько ручных меток было при калибровке"),
    },
    "face_pairs": {
        "_": "Пары-кандидаты в дубли лиц (ближайшие соседи по эмбеддингам).",
        "pair_id": _c("Номер пары"),
        "face_a": _c("Лицо A (меньший номер)"),
        "face_b": _c("Лицо B"),
        "kind": _c("near_identical / same_person / maybe_same"),
        "similarity": _c("Средний косинус по эмбеддерам"),
        "sims_json": _c("Косинус по каждой модели", J),
        "models_agree": _c("Все эмбеддеры за «тот же человек»", B),
        "phash_dist": _c("Расстояние Хэмминга dHash картинок"),
        "clip_image_sim": _c("Косинус CLIP картинок"),
        "quality_a": _c("Качество лица A", "0..1"),
        "quality_b": _c("Качество лица B", "0..1"),
        "suggestion": _c("Совет: keep_a / keep_b / keep_both"),
        "confidence": _c("Уверенность совета", "0..1"),
        "confident": _c("Уверенный дубль (один снимок)", B),
        "computed_at": _c("Посчитано", E),
    },
    "face_pair_progress": {
        "_": "Какие лица уже сравнены с соседями (для возобновления).",
        "face_id": _c("Лицо"),
        "model_name": _c("Модель эмбеддинга"),
        "computed_at": _c("Посчитано", E),
    },
    "face_dup_decisions": {
        "_": "Ручные/авто решения по парам дублей (только дописываются).",
        "id": _c("Номер решения"),
        "pair_id": _c("Пара (face_pairs.pair_id)"),
        "face_a": _c("Лицо A"),
        "face_b": _c("Лицо B"),
        "decision": _c("keep_a / keep_b / keep_both / drop_both / not_same_person / undone"),
        "source": _c("manual / auto"),
        "reviewer": _c("Кто"),
        "created_at": _c("Когда", E),
        "superseded_by": _SUPERSEDED,
    },
    "face_dup_groups": {
        "_": "Группы дублей (связные компоненты пар).",
        "group_key": _c("Ключ группы = наименьший face_id"),
        "face_ids_json": _c("Лица группы по убыванию качества", J),
        "size": _c("Размер группы"),
        "persons_json": _c("Люди внутри группы", J),
        "max_similarity": _c("Наибольшее сходство лица группы с лучшим кадром человека (D-076; без векторов — по парам)"),
        "min_similarity": _c("Наименьшее сходство с лучшим кадром — «сомнительность» группы в «Дубли лиц» (D-076)"),
        "confident": _c("Все связи уверенные", B),
        "suggested_keep": _c("Совет: какое лицо оставить"),
        "computed_at": _c("Посчитано", E),
        "domains_json": _c("Сайты снимков группы", J),
        "cross_domain": _c("Группа найдена на нескольких сайтах", B),
    },
    "image_dup_clusters": {
        "_": "Кластеры одинаковых снимков (scraper dups): строка на каждую просмотренную картинку.",
        "sha256": _c("Картинка"),
        "cluster_id": _c("Номер кластера (наименьший rowid картинки анализа в нём)"),
        "canonical_sha": _c("Канон кластера — самая крупная картинка"),
        "evidence": _c("Лучшая связь: copies / pages / dhash / clip", J),
        "best_dist": _c("Наименьший dHash до другой картинки кластера", "bits"),
        "size": _c("Картинок в кластере"),
        "own_domains_json": _c("Сайты, где найдена сама картинка", J),
        "domains_json": _c("Сайты всего кластера", J),
        "cross_domain": _c("Кластер встречается больше чем на одном сайте", B),
        "computed_at": _c("Посчитано", E),
    },
    "dup_scan_state": {
        "_": "Ход поиска дублей по всей базе: водяные знаки прохода (возобновление после обрыва).",
        "method": _c("Проход: images / faces"),
        "model_name": _c("Модель векторов"),
        "model_version": _c("Версия модели векторов"),
        "params_hash": _c("Ключ параметров (смена — полный проход)"),
        "last_face_id": _c("До какого лица досчитано"),
        "last_sha_rowid": _c("До какой картинки досчитано (rowid analysis_images)"),
        "pass_started_at": _c("Начало прохода", E),
        "pass_done": _c("Проход догнал базу", B),
        "stats_json": _c("Счётчики прохода", J),
        "updated_at": _c("Последнее обновление", E),
    },
    "face_clip_embeddings": {
        "_": "Кэш признаков лица для дообучения (эмбеддинг CLIP кропа лица).",
        "face_id": _c("Лицо"),
        "model_name": _c("Модель признаков (clip_b16)"),
        "model_version": _c("Версия признаков (с кропом)"),
        "dim": _c("Размер вектора; 0 — признаков нет (лицо мало, файла нет)"),
        "vector": _c("Вектор float16, L2-нормирован"),
        "created_at": _c("Когда посчитан", E),
    },
    "probe_models": {
        "_": "Дообученные на ручной разметке модели («зонды»), все версии; внедрена не больше одной на атрибут.",
        "id": _c("Номер версии"),
        "attribute": _c("Атрибут"),
        "model_name": _c("Имя модели в ответах (probe_clip_b16)"),
        "version": _c("Хэш меток, признаков и параметров"),
        "kind": _c("categorical / numeric"),
        "feature_set": _c("Признаки: clip или clip+arcface"),
        "feature_version": _c("Версия признаков"),
        "n_labels": _c("Меток с признаками в обучении"),
        "classes_json": _c("Классы зонда", J),
        "metrics_json": _c("Проверка, ансамбль, полнота, матрица ошибок", J),
        "weights": _c("Веса (npz без pickle)"),
        "deployed": _c("Внедрён (голосует в ансамбле)", B),
        "reason": _c("Почему внедрён или нет"),
        "trained_at": _c("Когда обучен", E),
        "label_watermark": _c("max(manual_labels.id) на момент обучения"),
    },
    "probe_runs": {
        "_": "Журнал запусков дообучения (вручную и автоматически).",
        "id": _c("Номер запуска"),
        "source": _c("manual / auto"),
        "started_at": _c("Начало", E),
        "finished_at": _c("Конец", E),
        "label_watermark": _c("max(manual_labels.id) на момент запуска"),
        "status": _c("running / done / partial / failed"),
        "summary_json": _c("Итог по атрибутам", J),
    },
    "face_pose": {
        "_": "Поза головы: ответ каждого оценщика по лицу (последний прогон фильтра «анфас»).",
        "face_id": _c("Лицо"),
        "backend": _c("Оценщик (mediapipe, ddfa, sixdrepnet360_lp …)"),
        "yaw": _c("Поворот вокруг вертикали: > 0 — нос к левому краю кадра", "deg"),
        "pitch": _c("Наклон: > 0 — голова опущена", "deg"),
        "roll": _c("Крен в плоскости кадра: > 0 — по часовой", "deg"),
        "cone": _c("Угол направления лица к оси камеры: arccos(cos yaw · cos pitch)", "deg"),
        "confidence": _c("Уверенность оценщика", "0..1"),
        "runtime_ms": _c("Время оценки", "ms"),
        "error": _c("Почему оценщик не ответил"),
        "computed_at": _c("Посчитано", E),
    },
    "face_pose_decision": {
        "_": "Итог фильтра позы «анфас» по лицу: keep / reject / uncertain.",
        "face_id": _c("Лицо"),
        "filter_version": _c("Версия фильтра: выбор, пороги, оценщики (сменилась — пересчёт)"),
        "used": _c("Чем посчитан итог: оценщик, ансамбль или запасной"),
        "fallback": _c("Итог дал запасной оценщик", B),
        "yaw": _c("Итоговый yaw", "deg"),
        "pitch": _c("Итоговый pitch", "deg"),
        "roll": _c("Итоговый roll", "deg"),
        "cone": _c("Итоговый угол конуса", "deg"),
        "spread": _c("Наибольшее расхождение оценщиков ансамбля", "deg"),
        "confidence": _c("Уверенность итога", "0..1"),
        "decision": _c("keep / reject / uncertain"),
        "reason": _c("pose_not_frontal / pose_tilted / pose_uncertain / pose_unknown"),
        "computed_at": _c("Посчитано", E),
    },
    "video_face_tracks": {
        "_": "Следы лиц в видео (D-066): лицо, прослеженное по кадрам, — один человек; на сохранённых кадрах.",
        "video_sha256": _c("Видео (analysis_videos.sha256)"),
        "track_id": _c("Номер следа внутри видео"),
        "frame_sha256": _c("Сохранённый кадр (analysis_images.sha256) с лицом этого следа"),
        "frame_ms": _c("Время кадра в видео", "ms"),
        "x": _c("Рамка лица на кадре: левый край", "px"),
        "y": _c("Рамка лица: верх", "px"),
        "w": _c("Рамка лица: ширина", "px"),
        "h": _c("Рамка лица: высота", "px"),
    },
    "face_level": {
        "_": "Выравнивание лица к 0°: наклон головы набок и на сколько повёрнут кроп (исходник не меняется).",
        "face_id": _c("Лицо"),
        "measured": _c("Наклон головы (медиана голосов): > 0 — по часовой", "deg"),
        "votes_json": _c("Голоса: линия глаз по 5 точкам и наклон по каждому оценщику позы", J),
        "rotated": _c("На сколько повёрнут кроп в папке лиц и выгрузке (0 — не поворачивали)", "deg"),
        "note": _c("Пояснение: выпрямлено / почему не повёрнут"),
        "computed_at": _c("Посчитано", E),
    },
    "analysis_state": {
        "_": "Что посчитал последний проход анализа: версии моделей, отпечаток кода и настроек (проверка полноты, D-069).",
        "key": _c("Ключ (manifest)"),
        "value_json": _c("Версии моделей и эмбеддеров прохода, незагрузившиеся модели, отпечаток полного прохода", J),
        "updated_at": _c("Записано", E),
    },
    "photo_pair_checks": {
        "_": "Проверка пар снимков по пикселям (D-076): тот же ли это снимок — кэш, чтобы не считать снова.",
        "sha_a": _c("Картинка (меньший sha256 пары)"),
        "sha_b": _c("Картинка (больший sha256 пары)"),
        "algo": _c("Версия проверки (photo-dups-v1); другая — пара проверяется заново"),
        "kind": _c("same — тот же снимок / crop — подрезка / placeholder — размытая заглушка / пусто — разные"),
        "container": _c("У подрезки и заглушки: a или b — какая копия вмещает другую"),
        "metrics_json": _c("Меры: форма, ΔE самого непохожего места, детали, точки ORB, масштаб, доля внутри", J),
        "checked_at": _c("Проверено", E),
    },
    "photo_merges": {
        "_": "Журнал склейки полных дублей фото (D-076): худшая копия → лучшая; файлы — в карантине.",
        "id": _c("Номер записи"),
        "merged_sha": _c("Худшая копия (ушла в карантин)"),
        "kept_sha": _c("Лучшая копия (осталась)"),
        "kind": _c("same / crop / placeholder"),
        "metrics_json": _c("Меры сходства пары", J),
        "kept_image_id": _c("Строка сбора лучшей копии, к которой привязаны строки худшей (images.duplicate_of)"),
        "merged_image_ids_json": _c("Строки сбора худшей копии (стали deleted)", J),
        "files_json": _c("Файлы худшей копии: путь и перенесён ли в карантин", J),
        "pages_json": _c("Страницы, где встречалась худшая копия (перенесены во вхождения лучшей)", J),
        "quarantine": _c("Каталог карантина (collector/deleted/<время>/, manifest.json)"),
        "labels_moved_json": _c("Ручные метки и решения, перенесённые на лица лучшей копии", J),
        "status": _c("merged — склеено / skipped — не склеено (ручное не перенести), причина в note"),
        "note": _c("Пояснение: размеры копий или почему не склеено"),
        "merged_at": _c("Когда", E),
    },
    "face_dup_face_decisions": {
        "_": "Решения по лицам внутри групп дублей (keep / drop / undone).",
        "id": _c("Номер решения"),
        "face_id": _c("Лицо"),
        "group_key": _c("Группа (face_dup_groups.group_key)"),
        "decision": _c("keep / drop / undone"),
        "source": _c("manual / auto"),
        "reviewer": _c("Кто"),
        "created_at": _c("Когда", E),
        "superseded_by": _SUPERSEDED,
    },
    "analysis_videos": {
        "_": "Видео для анализа: из них вынимаются кадры с лицами.",
        "sha256": _c("SHA-256 видео"),
        "video_id": _c("Видео коллектора (videos.video_id)"),
        "path": _c("Путь к файлу"),
        "status": _c("pending / done / failed / skipped"),
        "duration_s": _c("Длительность", "s"),
        "frames_seen": _c("Кадров просмотрено"),
        "frames_kept": _c("Кадров оставлено"),
        "error": _c("Ошибка"),
        "processed_at": _c("Обработано", E),
    },
    "manual_faces": {
        "_": "Лица, добавленные человеком (модели их не нашли).",
        "face_id": _c("Лицо (faces.face_id)"),
        "sha256": _c("Картинка"),
        "reviewer": _c("Кто добавил"),
        "created_at": _c("Когда добавлено", E),
        "removed_at": _c("Когда убрано", E),
        "removed_by": _c("Кто убрал"),
    },
    "effective_attributes": {
        "_": "Представление: действующее значение атрибута (ручная метка, иначе ансамбль).",
        "face_id": _c("Лицо"),
        "attribute": _c("Атрибут"),
        "value": _c("Действующее значение"),
        "value_num": _c("Действующее число"),
        "source": _c("manual / model"),
        "confidence": _c("Уверенность (ручная — 1)", "0..1"),
        "manually_verified": _c("Проверено человеком", B),
        "model_value": _c("Ответ ансамбля"),
        "model_confidence": _c("Уверенность ансамбля", "0..1"),
        "agreement_score": _c("Согласие моделей", "0..1"),
        "n_models": _c("Моделей голосовало"),
        "rule_version": _c("Версия правил"),
        "reviewer": _c("Кто поставил ручную метку"),
        "labeled_at": _c("Когда поставлена ручная метка", E),
    },
    "excluded_faces": {
        "_": "Представление: лица, убранные решением по дублям.",
        "face_id": _c("Лицо"),
        "decision": _c("Решение"),
        "source": _c("manual / auto"),
        "decision_id": _c("Номер решения"),
    },
    "v_face_full": {
        "_": "Представление: лицо + качество + человек + картинка + отметки «убрано» и «вручную».",
        "face_id": _c("Лицо"),
        "sha256": _c("Картинка (analysis_images.sha256)"),
        "image_id": _c("Картинка коллектора"),
        "x": _c("Рамка: левый край", "px"),
        "y": _c("Рамка: верхний край", "px"),
        "w": _c("Рамка: ширина", "px"),
        "h": _c("Рамка: высота", "px"),
        "det_score": _c("Уверенность детектора", "0..1"),
        "detector": _c("Детектор"),
        "reject_reason": _c("Почему негодное"),
        "created_at": _c("Создано", E),
        "quality": _c("Итоговое качество (face_quality.total)", "0..1"),
        "yaw": _c("Поворот", "deg"),
        "pitch": _c("Наклон", "deg"),
        "roll": _c("Наклон к плечу", "deg"),
        "sharpness_score": _c("Оценка резкости", "0..1"),
        "person_id": _c("Человек"),
        "similarity": _c("Сходство с человеком", "0..1"),
        "is_best": _c("Лучшее лицо человека", B),
        "image_path": _c("Путь к картинке"),
        "image_width": _c("Ширина картинки", "px"),
        "image_height": _c("Высота картинки", "px"),
        "source_kind": _c("image / video_frame"),
        "excluded": _c("Убрано решением по дублям", B),
        "is_manual_face": _c("Лицо добавлено вручную", B),
        "manual_labels": _c("Сколько текущих ручных меток"),
    },
    "v_image_summary": {
        "_": "Представление: сводка по разобранной картинке (лица, люди, качество) — считается при "
             "чтении из analysis_images, faces и face_quality (D-067).",
        "image_id": _c("Картинка коллектора (database.sqlite: images.image_id)"),
        "sha256": _c("Картинка анализа (analysis_images.sha256)"),
        "face_count": _c("Сколько лиц найдено"),
        "has_face": _c("Есть настоящее лицо (не ложное, не мелкое, не дубль)", B),
        "has_person": _c("Есть годное лицо", B),
        "person_count": _c("Сколько годных лиц"),
        "quality_score": _c("Лучшее качество годного лица (нет годных — лучшее из всех)", "0..1"),
        "blur_score": _c("Наибольшая резкость лица"),
        "detector": _c("Детектор, разобравший картинку"),
        "analyzed_at": _c("Разобрано", E),
    },
    "v_face_pairs": {
        "_": "Представление: пары-кандидаты с текущими персонами лиц (face_person при чтении, D-067).",
        "pair_id": _c("Номер пары"),
        "face_a": _c("Лицо A (меньший номер)"),
        "face_b": _c("Лицо B"),
        "person_a": _c("Человек лица A сейчас (NULL — лицо вне персон)"),
        "person_b": _c("Человек лица B сейчас (NULL — лицо вне персон)"),
        "kind": _c("near_identical / same_person / maybe_same"),
        "similarity": _c("Средний косинус по эмбеддерам"),
        "sims_json": _c("Косинус по каждой модели", J),
        "models_agree": _c("Все эмбеддеры за «тот же человек»", B),
        "phash_dist": _c("Расстояние Хэмминга dHash картинок"),
        "clip_image_sim": _c("Косинус CLIP картинок"),
        "quality_a": _c("Качество лица A на момент поиска пары", "0..1"),
        "quality_b": _c("Качество лица B на момент поиска пары", "0..1"),
        "suggestion": _c("Совет: keep_a / keep_b / keep_both"),
        "confidence": _c("Уверенность совета", "0..1"),
        "confident": _c("Уверенный дубль (один снимок)", B),
        "computed_at": _c("Посчитано", E),
    },
    "v_current_manual_labels": {
        "_": "Представление: текущие ручные метки (не заменённые и не снятые).",
        "id": _c("Номер метки"),
        "face_id": _c("Лицо"),
        "attribute": _c("Атрибут"),
        "value": _c("Значение"),
        "reviewer": _c("Кто"),
        "created_at": _c("Когда", E),
        "note": _c("Комментарий"),
    },
}

DICTIONARY: dict[str, dict[str, dict[str, Any]]] = {COLLECTOR: _COLLECTOR, ANALYSIS: _ANALYSIS}

# Колонка «последнего изменения» таблицы — для «изменено» на странице «Базы данных».
TIME_COLUMNS: dict[str, dict[str, str]] = {
    COLLECTOR: {
        "runs": "started_at", "blocked_attempts": "attempted_at", "images": "created_at",
        "links": "discovered_at", "image_files": "first_seen_at", "downloads": "updated_at",
        "sites": "updated_at", "image_occurrences": "first_seen_at", "videos": "created_at",
        "feed_pages": "updated_at", "site_categories": "updated_at", "link_labels": "updated_at",
        "site_titles": "seen_at",
        "schema_migrations": "applied_at",
    },
    ANALYSIS: {
        "image_analysis_legacy": "updated_at", "analysis_images": "analyzed_at", "faces": "created_at",
        "face_quality": "computed_at", "persons": "updated_at", "face_person": "assigned_at",
        "analysis_jobs": "updated_at", "face_detections": "computed_at",
        "face_embeddings": "computed_at", "image_embeddings": "computed_at",
        "face_attribute_predictions": "computed_at", "prediction_archive": "archived_at",
        "face_attribute_ensemble": "computed_at", "manual_labels": "created_at",
        "review_flags": "created_at", "manual_person_assignments": "created_at",
        "manual_face_constraints": "created_at", "manual_best_face": "created_at",
        "ensemble_rules": "created_at", "face_pairs": "computed_at",
        "face_pair_progress": "computed_at", "face_dup_decisions": "created_at",
        "face_dup_groups": "computed_at", "face_dup_face_decisions": "created_at",
        "analysis_videos": "processed_at", "manual_faces": "created_at",
        "image_dup_clusters": "computed_at", "dup_scan_state": "updated_at",
        "face_clip_embeddings": "created_at", "probe_models": "trained_at", "probe_runs": "started_at",
        "face_pose": "computed_at", "face_pose_decision": "computed_at", "face_level": "computed_at",
        "analysis_state": "updated_at", "schema_migrations": "applied_at",
        "photo_pair_checks": "checked_at", "photo_merges": "merged_at",
    },
}


def table_info(kind: str, table: str) -> dict[str, Any]:
    return DICTIONARY.get(kind, {}).get(table, {})


def table_description(kind: str, table: str) -> Optional[str]:
    return table_info(kind, table).get("_")


def column(kind: str, table: str, col: str) -> Optional[Col]:
    entry = table_info(kind, table).get(col)
    return entry if isinstance(entry, Col) else None


def rows_for(kind: str) -> list[tuple[str, str, str, str, Optional[str], int, Optional[str]]]:
    """Строки meta_columns для базы: (db, tbl, col, description, unit, deprecated, note)."""
    out = []
    for table in sorted(DICTIONARY[kind]):
        entries = DICTIONARY[kind][table]
        out.append((kind, table, TABLE_KEY, entries.get("_", ""), None, 0, None))
        for name in sorted(k for k in entries if k != "_"):
            c = entries[name]
            out.append((kind, table, name, c.description, c.unit, int(c.deprecated), c.note))
    return out


def dictionary_hash(rows: list[tuple[Any, ...]]) -> str:
    return hashlib.sha256(json.dumps(sorted(rows, key=lambda r: (r[1], r[2])),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


META_COLUMNS_SCHEMA = """
    CREATE TABLE IF NOT EXISTS meta_columns (
        db           TEXT    NOT NULL,
        tbl          TEXT    NOT NULL,
        col          TEXT    NOT NULL,      -- '' — описание таблицы
        description  TEXT    NOT NULL,
        unit         TEXT,
        deprecated   INTEGER NOT NULL DEFAULT 0,
        note         TEXT,
        PRIMARY KEY (db, tbl, col)
    )
"""


def sync_meta_columns(db: Any, kind: str) -> bool:
    """Пересеять meta_columns, если словарь в коде изменился. True — пересеяно.

    Дёшево: сравнение хэша нескольких сотен строк. ``db`` — ``Database``.
    """
    if getattr(db, "read_only", False):
        return False
    exists = db.query_one("SELECT 1 AS x FROM sqlite_master WHERE type = 'table' AND name = 'meta_columns'")
    if exists is None:
        return False
    wanted = rows_for(kind)
    stored = [tuple(r) for r in db.query_all(
        "SELECT db, tbl, col, description, unit, deprecated, note FROM meta_columns")]
    if dictionary_hash(stored) == dictionary_hash(wanted):
        return False
    with db.transaction():
        db.execute("DELETE FROM meta_columns")
        for row in wanted:
            db.execute("INSERT INTO meta_columns (db, tbl, col, description, unit, deprecated, note) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?)", row)
    return True


def kind_of(db: Any) -> Optional[str]:
    """Какая это база по таблицам: images — сбор, faces — анализ."""
    names = {r["name"] for r in db.query_all(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('images', 'faces')")}
    if "images" in names:
        return COLLECTOR
    if "faces" in names:
        return ANALYSIS
    return None
