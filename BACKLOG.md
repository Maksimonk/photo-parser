# BACKLOG

Приоритеты: P0 — потеря данных / блокирует цели ночи; P1 — важно; P2 — желательно.
Статус: [ ] не начато, [~] в работе, [x] сделано, [-] отложено/отказ (с причиной).
Ссылки `A#N` — номер находки в приложении A файла AUDIT.md.

## Фазы

- [x] P0 Фаза 1 — аудит (AUDIT.md), бэклог, замер скорости
- [x] P0 Фаза 2 — регрессионная сетка (fixtures, локальный сервер, E2E с настоящим Chromium)
- [x] P0 Фаза 3 — отказоустойчивое хранилище, рестарт одной командой
- [x] P0 Фаза 4 — укрепление сбора и краевые случаи
- [~] P1 Фаза 4b — скорость: метрики, AIMD, бенчмарк, SPEED.md
- [x] P1 Фаза 5 — анализ лиц (pipeline + baseline) + ревью (7 P1, 14 P2 — исправлены)
- [x] P1 Фаза 6 — LLM_INTEGRATION_PROPOSALS.md (только документ)
- [ ] P0 Финал — crash-test SIGKILL, README, MORNING_REPORT.md

## Фаза 2 — регрессионная сетка

- [x] P0 Фикстура-сайт `tests/fixture_site.py` + страницы `tests/fixtures/site/` (статик, lazy, css-bg, meta/noscript, infinite, load-more, пагинация, карусель, cookie, newsletter, age-gate, captcha, битые картинки, 404/500, редиректы, robots, cp1251)
- [x] P0 pytest-маркеры `browser`/`slow`, автопропуск без порта/браузера; автоизоляция `PHOTO_PARSER_DATA_DIR` и `.env` для всех тестов (A: tests/conftest.py:13, envfile.py:28)
- [x] P0 E2E: текущее поведение `_run_capture_on_page` на каждой странице (характеризация); известные баги — `xfail(strict=True)` до исправления
- [x] P1 CI: ставить chromium в GitHub Actions, флаг «E2E обязателен»

## Фаза 3 — хранилище

- [x] P0 Блокировка единственного экземпляра сборщика (flock `database/collector.lock`) (A: storage.py:116/177, crawl→storage.py:121)
- [x] P0 Дашборд не убивает чужие/работающие процессы: kill только при подтверждённом health и без lock сборщика (A: server.py:245/257)
- [x] P0 Content-addressed файлы `raw_all/ab/cd/<sha256>.<ext>`; запись идемпотентна; без listdir-счётчика (A: storage.py:116/249)
- [x] P0 Таблица `image_files(sha256 UNIQUE)`; дубликат и строка — одной транзакцией (A: storage.py:424)
- [x] P0 Очередь `links`: attempts, last_error, http_status, next_retry_at, lease_owner, lease_expires_at, final_url; статусы `captcha`, `gone`, `dead`, `robots`; атомарный claim с lease; reclaim просроченных; backoff с джиттером; max attempts → `dead` (A: repository.py:728/1019)
- [x] P0 runs: pid/host/heartbeat; при старте `running` с мёртвым владельцем → `interrupted` (A: main.py:586/589)
- [x] P0 SIGINT/SIGTERM: мягкая остановка, lease текущей страницы освобождается, браузер закрывается
- [x] P0 Авто-бэкап БД перед новыми миграциями (sqlite backup API), миграции 008+ только добавляют
- [x] P0 `python -m scraper run|resume|status|retry-failed|verify|sweep|migrate|analyze|export`; `run` на существующей БД = resume; без интерактивных вопросов
- [x] P0 Orphan sweeper: `*.tmp`, файлы без строк (в карантин, не удалять), строки без файлов (`deleted` только по `--apply`)
- [x] P0 Миграция старого хранилища: dry-run на копии, сверка (счётчики, sha256 файлов), бэкап
- [x] P1 Таблица `downloads` (очередь DOM/hi-res кандидатов) с lease/backoff; отрицательный кэш спекулятивных URL (A: browser.py:1978)
- [x] P1 Таблица `sites` (robots, crawl-delay, AIMD-состояние, backoff домена)
- [x] P1 `image_occurrences` — на каких страницах встречалась картинка (для анализа)
- [x] P1 Ошибки хранения фатальны: ENOSPC/DatabaseError останавливают прогон, страница не `parsed` (A: network_capture.py:70)
- [x] P1 batch_size>1: flush перед mark_parsed (A: crawl.py:364)
- [ ] P1 Атомарная запись settings.json / блок-листов / .env (A: settings.py:660)
- [ ] P1 Логи best-effort: OSError в tee/activity не роняет сбор; ротация errors.log (A: console.py:43/46, errors.py:24)
- [ ] P2 Время в SQLite в сортируемом виде (новые поля — epoch; старые колонки не трогаем без решения человека) (A: clock.py:12, migrations.py:185)
- [ ] P2 `--link-duplicates` не должен ставить `duplicate` строкам со своим файлом (A: repository.py:341)
- [x] P2 Удалить мёртвый код по таблице AUDIT §7 (`83933d2`)

## Фаза 4 — сбор и краевые случаи

- [x] P0 visit возвращает исход: HTTP-статус документа (404/410 → `gone`; 429/503 → retry с Retry-After + backoff домена; 5xx → retry; не-HTML → skip) (A: browser.py:1840)
- [x] P0 Капча не пройдена → статус `captcha`, backoff домена, в автономном режиме без ожидания (A: browser.py:1885)
- [x] P0 Падение/зависание браузера: распознавать TargetClosed, перезапуск сессии, ссылка не `failed`; watchdog с дедлайном страницы убивает Chromium; рестарт контекста каждые N страниц (A: browser.py:438, tabs.py:116)
- [x] P0 Лимит времени не помечает неоткрытую страницу `parsed` (A: main.py:522)
- [x] P0 Проверка картинки: magic bytes + декодирование; HTML/обрезанные/пустые → не файл, строка `skipped`/`failed`; лимит размера; мин. сторона (конфиг) (A: storage.py:207/244)
- [x] P1 `context.request` → `dispose()`; лимит размера тела (A: browser.py:1779, network_capture.py:43)
- [x] P1 DOM: `og:image`, `twitter:image`, `link[rel=image_src]`, `<noscript>`, все `url()` и `image-set()`, srcset по спецификации (запятые, data:-плейсхолдеры), `<a href>` на оригинал (A: browser.py:1657/1686)
- [x] P1 Cookie-кнопки: точное совпадение внутри баннера; newsletter — закрыть; age-gate — не подтверждать, логировать (A: browser.py:1566/1583)
- [x] P1 Ложная капча (reCAPTCHA v3 бейдж) — только видимый блокирующий виджет (A: detect.py:12)
- [x] P1 Ссылки резолвить от финального URL (`a.href`), редиректы — алиас parsed (A: browser.py:1999)
- [x] P1 Кривой href не роняет страницу (A: urls.py:173); ловушки обхода: длина URL, не-HTML расширения (A: crawl.py:102)
- [x] P1 robots.txt (Disallow для найденных ссылок, Crawl-delay для всех запросов домена)
- [x] P1 Автономный режим: ни одного `input()`; вопросы получают безопасный дефолт (A: browser.py:248, crawl.py:346)
- [ ] P1 Карусели: `aria-roledescription=carousel`, контейнеры `overflow-x`
- [x] P1 Диск: проверка свободного места перед страницей, мягкая остановка
- [x] P1 phash сразу при сохранении
- [ ] P2 `data:` (крупные) и `blob:` картинки; JSON-LD image; shadow DOM; iframes
- [ ] P2 IDN/percent-encoding в url_key (меняет ключи старых строк — нужна миграция и решение)

## Фаза 4b — скорость

- [x] P1 Метрики: pages/min, images/min, bytes/s, ошибки по доменам, p50/p95 времени страницы, память браузера; `status` показывает их
- [x] P1 Конфиг конкуренции: N браузерных воркеров; на домен — max параллельно + мин. задержка
- [x] P1 AIMD-троттлинг по домену (429/503/таймауты/капча → резкое снижение)
- [x] P1 Быстрый HTTP-загрузчик для `downloads` с лимитами по домену
- [ ] P1 Адаптивные ожидания вместо фиксированных (сеть затихла — идём дальше), профиль `fast`
- [ ] P1 Бенчмарк на фикстуре + лёгкий живой тест; SPEED.md

## Фаза 5 — анализ лиц

- [x] P1 Схема analysis.sqlite: analysis_jobs (lease/retry), prefilter, faces, face_quality, persons, face_person
- [x] P1 FaceDetector (YuNet OpenCV, fallback Haar), FaceEmbedder (SFace), загрузка моделей с проверкой sha256
- [x] P1 Метрики качества (поза, резкость, разрешение, экспозиция, глаза, окклюзия, центрирование) + взвешенный итог
- [x] P1 Кластеризация личностей (инкрементальная), лучший кадр, reject_reason, экспорт `export/best/`
- [x] P1 Тесты: синтетика для метрик; интеграция на лицензионно чистом фото

## Найдено по ходу (новые пункты добавляются сюда)

- [x] P1 `ask_reparse` падал при `sys.stdin is None` (демон/cron) — исправлено
- [x] P1 автономный режим протекал в процесс после прогона (меню переставало спрашивать) — исправлено
- [x] P1 одна капча-заглушка ставила весь домен на 30 мин даже для виджета в форме — пауза теперь пропорциональна (сильная/слабая)
- [ ] P1 flaky: один раз упал неизвестный тест полного прогона (повторы зелёные) — следить
- [ ] P2 `batch_size>1`: flush перед mark_parsed (сейчас flush в конце прогона и при apply_dom_meta)
- [ ] P2 E2E медленные (~6 с/тест): общий браузер на сеанс pytest
- [x] P1 crash-test нашёл: `blob:` URL (случайный UUID на каждый визит) плодил строки — исправлено
- [x] P1 одиночный HTTP 500 ставил на паузу весь домен — теперь только 429/503/капча или серия 5xx
- [x] P1 тесты ходили в интернет за robots.txt — внешние хосты подменены
- [x] P1 воркеры: живые аренды соседей не отбираются, номер прогона атомарный
- [ ] P2 анализ: `--recluster` коммитит персоны с best_face_id=NULL до отдельной транзакции best (выгрузка уже не зависит; можно перенести в одну транзакцию)
- [ ] P2 время в старых колонках SQLite в формате `dd.mm.yyyy …` не сортируется (решение человека: миграция + дашборд)
- [ ] P2 IDN/percent-encoding в url_key (меняет ключи старых строк — нужна миграция)
- [ ] P2 `data:`-картинки крупного размера и shadow DOM закрытых компонентов не собираются
- [ ] P2 дашборд: фильтры/экспорт грузят всю таблицу в Python (A: server.py:498) — для 1М строк перенести в SQL
- [ ] P2 errors.log без ротации (A: errors.py:24)
- [x] P2 мёртвый код по AUDIT §7 — удалён (`83933d2`)
- [x] P1 бенчмарк нашёл: загрузчик оставлял 1–6 аренд `in_progress` в конце прогона (575 из 576) — исправлено `c6c9d29`
- [x] P1 профилирование нашло: ожидание тишины страницы и лента считали загрузки фонового загрузчика — браузер ждал зря; исправлено `a219b89` (страница ~2× быстрее в `--fast`)
- [ ] P2 5 старых замечаний ruff (B905 zip без strict ×3, E731 lambda, B017) — CI ruff не гоняет
- [x] P1 живая проверка нашла: догадки «оригинала» на `thumb.wikimedia.org` всегда попадают в HTML (34 из 81 запроса) — догадки выключаются на хосте после 5 промахов (D-014, `44f7237`)
- [ ] P2 (решение человека) правило для Wikimedia: `thumb.wikimedia.org/…/thumb/…/NNNpx-x.jpg` → `upload.wikimedia.org/…/x.jpg` — даст оригиналы, но по десяткам МБ
