# photo-parser

Открывает страницу в Chromium (Playwright) и сохраняет **image-ответы из Network** — как список картинок в Sources браузера (контент, lazy-load, реклама, iframe), без видео. Счётчики аналитики (Adobe `/b/ss/`, 1×1 GIF и т.п.) отбрасываются: это не картинки страницы.

Картинки лежат в файловой системе, все метаданные — в **SQLite** (`data/database/database.sqlite`).
База — основное долговременное хранилище: записи из неё не удаляются, а постепенно
обогащаются (технические метаданные → дедупликация → ручная проверка → ML-анализ).

По умолчанию браузер **с окном** (`--headed`).

## Установка

```bash
cd ~/Code/photo-parser
python3 -m venv photo_parser
source photo_parser/bin/activate
pip install -r requirements.txt
playwright install chromium

# для разработки и тестов
pip install -r requirements-dev.txt
pytest
# на GitHub тесты гоняются автоматически (.github/workflows/test.yml)
```

SQLite отдельно ставить не нужно: модуль `sqlite3` входит в стандартную библиотеку Python,
а файл базы и её схема создаются автоматически при первом запуске.
`Pillow` нужен для размеров/формата картинок и pHash; без него сбор работает,
но эти поля останутся `NULL`.

Playwright ставит собственную сборку **Chrome for Testing** — это по умолчанию.
Можно открыть **ваш Google Chrome** с уже сохранёнными логинами (см. ниже).

## Запуск

```bash
# интерактивное меню (статистика, clean-all, сбор URL, …)
python main.py
# или явно:
python main.py --menu

# с окном (по умолчанию) — Chrome for Testing
python main.py --url "https://example.com/article"

# без GUI
python main.py --url "https://example.com/article" --headless

# максимум качества: дольше ждать, больше проходов скролла
python main.py --url "https://..." --settle-ms 8000 --scroll-passes 3 --wait-ms 5000

# обойти сайт: исходная страница + ссылки с неё + ещё один уровень
python main.py --url "https://example.com/" --crawl-depth 2 --max-pages 100
```

В меню пункт **9) Настройки** пишет `data/database/settings.json`. Ввод: `max_pages=2`, сброс: `max_pages=none`.
`help` вверху раздела — описание каждого ключа (`help max_pages` — один).
Если volume-ключи не трогали, по умолчанию **crawl_depth=0**: только стартовый URL.
`time_limit_seconds` по умолчанию бесконечный.

Запрещённые домены, ссылки и шаблоны лежат в **`data/database/block/`** — три текстовых файла, один пункт на строку, комментарии с `#`:

- `domains.txt` — домен и поддомены (`youtube.com` закрывает `music.youtube.com`)
- `urls.txt` — точная страница (`https://example.com/login`)
- `patterns.txt` — regexp Python (`/(login|cart)(/|$)`)

Образцы: `examples/block/`. В меню: `blocked_domains+=ads.example.com`, `blocked_urls+=https://example.com/login`, `blocked_patterns+=/(login|cart)(/|$)`.
Сайт может быть сразу в нескольких списках.

Флаги `allow_blocked_domains` / `allow_blocked_urls` / `allow_blocked_patterns`:
- `false` — не парсить, только уведомление;
- `true` — парсить несмотря на список (уведомление всё равно будет);
- **None (флаг опущен)** — уведомление, но парсинг проводится.

Попытки открыть URL из этих списков пишутся в таблицу `blocked_attempts`.
Старый `data/block/`, `data/blocklist/` или `data/blocklist.json` подхватывается, если `data/database/block/` ещё пуст.
Код: `code/collector/parser/block/`.

## Обход сайта (`--crawl-depth`)

Порядок строго такой:

1. Собрать фотографии с **исходного** URL (как обычно: Network, скролл, srcset).
   Каждый файл и строка в `images` пишутся сразу, не дожидаясь конца страницы.
2. Ссылки на страницы пишутся в `links` по мере появления в DOM (после загрузки,
   во время скролла): и **свой сайт**, и внешние. У каждой строки свой `domain`.
3. Следующие страницы открываются после того, как текущая дошла до конца.
   Пока есть хотя бы одна unparsed-ссылка с **текущим page_domain** — ходим только
   по ним, даже если внешняя ссылка лежит ближе по глубине.
4. Когда доступный сайт исчерпан (нет unparsed в пределах `--crawl-depth`), можно переходить на внешние. Новый сайт сам становится page_domain: его тоже разбираем целиком, прежде чем идти на следующий.
5. Страница со статусом `parsed` **никогда не открывается повторно** (кроме исходного `--url`, который вы указали явно).
6. Перед разбором — `parsing`. Успех — `parsed`. Вылет — `failed` (следующий запуск повторит). Kill посредине — останется `parsing`, тоже подхватится.

`--crawl-depth` — сколько раз рекурсивно запустить тот же алгоритм:

| Значение | Что будет |
|----------|-----------|
| `0` (по умолчанию) | Только исходный URL. Ссылки записываются в `links`, но по ним не ходят |
| `1` | Исходный URL и все страницы, на которые он ссылается |
| `2` | Ещё страницы, найденные на уровне 1 |
| `N` | N дополнительных уровней от исходного URL |

`--max-pages` (по умолчанию 200) — потолок страниц за один прогон.

Повторный запуск по тому же домену продолжает очередь: `parsed` пропускаются, новые и ранее не дошедшие до конца (вылет, обрыв) обрабатываются снова. Браузер один на весь обход.

`mailto:`, прямые ссылки на файлы картинок и `/logout` в очередь не попадают. Внешние http(s)-страницы попадают, но открываются только после своего сайта.

## Авторизация (сайты за логином)

Рекомендуемый способ — **отдельный профиль парсера**: логинитесь один раз вручную,
сессия сохраняется, обычный Chrome закрывать не нужно.

```bash
# первый раз: войти вручную, затем Enter в терминале
python main.py --url "https://www.instagram.com/mr_masya" \
  --channel chrome --user-data-dir --pause-after-load

# дальше сессия уже есть
python main.py --url "https://www.instagram.com/mr_masya" --channel chrome --user-data-dir
```

`--user-data-dir` без значения = `~/.photo-parser/chrome-profile`.

`--pause-after-load` — после открытия страницы парсер ждёт **Enter** в терминале:
успеете войти / принять cookies / пройти капчу вручную.

Если при обходе вылезла **капча**, парсер сам это замечает (reCAPTCHA, hCaptcha, Turnstile, Cloudflare, Yandex). В окне (`headed`) он ждёт, пока капча исчезнет, либо Enter. В `--headless` то же окно «включить» нельзя — открывается **отдельный Chrome**, cookies копируются туда и обратно, страница в headless перезагружается. Выключить: `captcha_assist=false` или `--no-captcha-assist`. Таймаут: `captcha_timeout=300` (0 = без лимита). Свои CSS (необязательно): `data/captcha/selectors.txt` (образец `examples/captcha/`). Код: `code/collector/parser/captcha/`.

По умолчанию скролл и клики слегка неровные (паузы, колесо маленькими шагами, мышь по кривой к кнопке карусели) — не маскировка под «живой браузер», а чтобы не стучать идеально ровно. Жесты (курсор, прокрутка, клики) в **3 раза быстрее**, чем «живой» темп; паузы после загрузки страницы (`settle` / `wait` / `quiet`) не ускоряются. В окне (`headed`, не `--headless`) поверх страницы рисуется красная точка — системный курсор Playwright не двигает. Выключить жесты: `humanize=false` или `--no-humanize`. Код: `code/collector/parser/humanize/`.

Профиль вашего повседневного Chrome (`--system-profile`) тоже возможен, но требует
**полностью закрыть Chrome** и часто конфликтует с запущенным браузером:

```bash
python main.py --url "https://..." --channel chrome --system-profile --pause-after-load
```

Альтернатива — подключиться к **уже запущенному** Chrome:

```bash
# 1) полностью закройте Chrome, затем:
/Applications/Google\ Chrome.app/Contents/MacOS/Google\ Chrome \
  --remote-debugging-port=9222 \
  --user-data-dir="$HOME/Library/Application Support/Google/Chrome"

# 2) в другом терминале:
python main.py --url "https://..." --cdp http://127.0.0.1:9222 --pause-after-load
```

## Как добывается максимальное качество

1. В `--headless` — viewport 1920×1080 и `device_scale_factor=2`, чтобы браузер просил 2x/широкие варианты из `srcset`. В `--headed` окно открывается развёрнутым, а масштаб берётся от экрана (на Retina это те же 2x) — иначе часть страницы уезжает за край окна.
2. Кликает вкладки сразу после загрузки. На **каждом шаге скролла** прокликивает
   слайдер, который сейчас в кадре (один раз). После прохода — добор тех, что
   проскочили. Все карусели на каждом шаге не крутит: на сайте без них это был бы простой.
3. Пауза `--settle-ms`, затем адаптивная прокрутка — догружаются lazy-фото и рекламные баннеры.
4. Ожидание «тишины»: сбор считается законченным, если `--quiet-ms` не приходят новые картинки.
5. Затем разбор DOM: самый широкий кандидат из `srcset`, ссылки на файлы изображений, CSS-фоны; плюс эвристики оригинала — снятие `?w=`/`?h=`/`resize`, путей вида `/500x300/`, суффиксов `_thumb`, и `/thumb/` у MediaWiki.
6. Кандидаты качаются через контекст браузера (те же куки), не больше 150 URL за прогон.
   404 эвристик (`?w=` сняли, а такого файла нет) в БД не пишутся — это не наблюдения со страницы.

## Бесконечная лента (Instagram и подобные)

Прокрутка идёт по одному экрану и продолжается, **пока появляются новые картинки
или растёт высота страницы**. Останавливается, когда у низа ленты `--idle-rounds`
раз подряд ничего нового не пришло, либо сработал лимит.

```bash
# длинный профиль: до 40 минут и до 2000 прокруток
python main.py --url "https://www.instagram.com/mr_masya" \
  --channel chrome --user-data-dir \
  --max-scrolls 2000 --max-scroll-seconds 2400 --idle-rounds 5

# просто набрать 500 картинок и остановиться
python main.py --url "https://..." --max-images 500
```

Если лента подгружается медленно, увеличьте `--idle-rounds` — иначе парсер
решит, что фото закончились, хотя сеть ещё думает.

## Вкладки и скрытые блоки

На страницах вроде [clinica-ideal.ru](https://clinica-ideal.ru/#/doctors) услуги
переключаются кнопками `role="tab"` / `data-tab` (не ссылками). Картинки соседних
вкладок уже лежат в HTML, но с `loading="lazy"` и скрытой панелью браузер их
**не запрашивает**. Парсер кликает каждую видимую вкладку, ждёт ~700 ms.

Слайдеры: на каждом шаге скролла — только карусель **в кадре**, и только пока
не пройдена. После прохода — добор. «Назад» не жмёт.

Не нажимаются «Записаться», логин, cookies, удаление и стрелки «назад».
Отключить всё раскрытие: `--no-reveal-tabs`.

## Флаги

| Флаг | Значение |
|------|----------|
| `--headed` / `--headless` | Показывать окно браузера (по умолчанию показывать) |
| `--channel chrome` | Запустить ваш Google Chrome вместо Chrome for Testing |
| `--user-data-dir` | Постоянный профиль (без значения = `~/.photo-parser/chrome-profile`) |
| `--system-profile` | Профиль повседневного Chrome (Chrome должен быть закрыт) |
| `--profile-directory` | Default / Profile 1 / … |
| `--cdp URL` | Подключиться к уже запущенному Chrome |
| `--pause-after-load` | После загрузки ждать Enter (логин / cookies / капча) |
| `--no-captcha-assist` | Не ждать капчу и не открывать окно |
| `--captcha-timeout SEC` | Секунд на ручную капчу (300; 0 = без лимита) |
| `--no-humanize` | Ровный скролл и мгновенные клики, без пауз и кривой мыши |
| `--no-reveal-tabs` | Не кликать вкладки и слайдеры |
| `--settle-ms` | Пауза перед сбором, чтобы сайт догрузился (5000) |
| `--scroll-passes` | Сколько раз повторить полный цикл прокрутки (2) |
| `--idle-rounds` | Стоп после стольких проверок у низа без новых картинок (3) |
| `--max-scrolls` | Максимум прокруток за проход (300) |
| `--max-scroll-seconds` | Лимит времени на прокрутку, 0 = без лимита (600) |
| `--max-images` | Стоп, набрав столько картинок, 0 = без лимита |
| `--quiet-ms` | Нет новых картинок столько мс → загрузка закончена (2500) |
| `--wait-ms` | Пауза после скролла (3000) |
| `--device-scale-factor` | DPR браузера, 2 или 3 (только в `--headless`) |
| `--slow-mo` | Замедление действий, чтобы видеть глазами |
| `--out` | Каталог результата |
| `--menu` | Интерактивное меню (и по умолчанию, если нет других действий) |
| `--delete-run N` | Удалить прогон N и его фото из `data/collector/raw_all` |
| `--set-clean-password` | Задать/сменить пароль для `--clean-all` (хеш в `.env`) |
| `--clean-all` | Удалить БД + `raw_all`/`raw_run`/`sorted_by_categories` после ввода пароля |
| `--db PATH` | Файл SQLite (по умолчанию `data/database/database.sqlite`) |
| `--no-db` | Не писать метаданные в БД (только файлы и `manifest.jsonl`) |
| `--db-stats` | Показать сводку по базе и выйти |
| `--db-batch-size` | Сколько строк писать одной транзакцией (**1** = сразу) |
| `--enrich-phash` | Досчитать `phash` там, где он `NULL`, и выйти |
| `--enrich-page-title` | Дописать пустой `page_title` с той же `page_url` |
| `--link-duplicates` | Связать одинаковые `phash` через `duplicate_of` и выйти |
| `--crawl-depth N` | Глубина обхода сайта: 0 = только исходный URL, 1 = + ссылки с него, … |
| `--max-pages N` | Потолок страниц за прогон при обходе (200) |
| `--crawl-whole-site` | Только текущий домен, пока не кончатся ссылки |
| `--reparse-domain` | Снова открывать уже `parsed` страницы стартового домена |
| `--reparse-all` | Снова открывать уже `parsed` страницы на любом домене |
| `--time-limit-seconds SEC` | Лимит секунд на весь прогон (без флага — бесконечно) |

## Результат

```
data/
  collector/
    raw_all/                       # накопительная библиотека
    raw_run/
      run_00000000000000000001/
        00000000000000000001.jpg   # копии прогона (прямо в папке)
        …
        manifest.jsonl
        summary.json
    sorted_by_categories/          # пока пустая, под сортировку
  database/
    database.sqlite                # метаданные всех картинок за всё время
    settings.json
    block/                         # domains.txt, urls.txt, patterns.txt
```

Файл в `raw_run/run_N/` — жёсткая ссылка на файл в `raw_all/`: байты хранятся один раз,
хотя видны в обеих папках (на ФС без hardlink автоматически делается копия).

Пути настраиваются переменными окружения (можно положить в `.env` в корне проекта),
в коде ничего не зашито:

```text
PHOTO_PARSER_DATA_DIR   корень data/ (по умолчанию ./data)
PHOTO_PARSER_DB         файл SQLite
PHOTO_PARSER_RAW_ALL    накопительная папка
PHOTO_PARSER_RUNS       папка прогонов
PHOTO_PARSER_ENV        путь к .env (по умолчанию ./.env)
PHOTO_PARSER_CLEAN_PASSWORD_HASH   хеш пароля для --clean-all
```

| Переменная | Значение по умолчанию |
|------------|----------------------|
| `PHOTO_PARSER_DATA_DIR` | `data` — внутри `collector/` (фото) и `database/` (sqlite/json/block) |
| `PHOTO_PARSER_DB` | `<data>/database/database.sqlite` |
| `PHOTO_PARSER_RAW_ALL` | `<data>/collector/raw_all` |
| `PHOTO_PARSER_RUNS` | `<data>/collector/raw_run` |

```bash
# отдельный датасет и отдельная база, без правки кода
PHOTO_PARSER_DATA_DIR=/mnt/photos python main.py --url "https://..."
```

Нумерация сквозная и не переиспользует пропуски: следующий номер = максимальный существующий + 1.
Для фото максимум ищется среди `data/collector/raw_all/NNN….*`, для прогонов — среди папок `data/collector/raw_run/run_NNN…`
**и номеров прогонов в БД**: папку могли удалить (`--delete-run`, упавший запуск), но номер
переиспользовать нельзя — на него ссылаются `images.run_id`.
Если в библиотеке лежат `1, 2, 6, 7, 8`, следующее фото получит `9`.
`link_id` в таблице `links` считается так же: `MAX(link_id) + 1`. Если строку закрыли
(удалили), дырка не заполняется — берётся последнее наибольшее из оставшихся.

Имена: 20 цифр — `00000000000000000001.{ext}`, папки прогонов — `run_00000000000000000001`.
Дубликаты внутри одного прогона отсекаются по sha256. В `manifest.jsonl` виден размер каждого файла — по нему легко отобрать самые крупные версии.

## Удалить прогон

```bash
python main.py --delete-run 7
```

Удаляет папку `data/collector/raw_run/run_…0007` целиком и все фото **этого** прогона из `data/collector/raw_all`
(список берётся из `manifest.jsonl` прогона). Номера удалённого прогона и его фото больше не переиспользуются.

Записи в БД при этом **не удаляются**: они получают `download_status = 'deleted'`
и `reject_reason = 'run_deleted'`, а прогон в таблице `runs` — статус `deleted`.
История «этот URL мы уже видели» сохраняется навсегда.

## Полный сброс (`--clean-all`)

Для тестового датасета, когда нужно стереть всё и начать с нуля. Удобнее из меню
(`python main.py` → пункт 3), либо флагами:

```bash
python main.py --set-clean-password   # можно заранее
python main.py --clean-all            # спросит пароль → удалит БД + raw_all + raw_run + sorted_by_categories
```

Если пароль ещё не задан, clean-all сам предложит
`python main.py --set-clean-password` — достаточно нажать Enter и ввести пароль дважды,
затем подтвердить удаление вводом пароля.

В `.env` пишется только хеш (`PHOTO_PARSER_CLEAN_PASSWORD_HASH`), сам пароль — нет.
Файл `.env` в git не коммитится (есть `.env.example`). Так обычно и хранят локальные
секреты CLI; Keychain/облачные vault’ы здесь избыточны — это защита от случайного
удаления, а не от злоумышленника с доступом к вашей машине.

# База данных

## Почему SQLite

Метаданных много и они долговременные, а сам процесс — один локальный парсер:

- один файл, нулевая эксплуатация: не нужен сервер, порты, роли, бэкап-агент;
- полноценный SQL с индексами: выборки по домену, размеру, статусу, `NULL`-полям;
- транзакции: пачка картинок пишется атомарно, при обрыве не остаётся полузаписи;
- спокойно живёт на десятках миллионов строк, если не хранить в ней сами файлы;
- при переезде на PostgreSQL меняется только слой соединения — SQL и схема почти те же.

Сами изображения в БД **не хранятся**. В таблице лежит только относительный путь
(`collector/raw_all/00000000000000000001.jpg`), поэтому файл базы остаётся маленьким,
а датасет можно перенести на другую машину целиком.

## Где база и как создаётся

```text
data/database/database.sqlite
```

Создаётся автоматически при первом запуске: каталог, файл и схема.
Отдельной команды «инициализировать базу» не нужно, но её можно вызвать явно:

```bash
python main.py --db-stats          # откроет/создаст БД, накатит миграции, покажет сводку
```

Схема версионируется миграциями (`code/collector/parser/db/migrations.py`), уже применённые
записаны в таблице `schema_migrations`:

```text
001_initial_schema   таблицы runs / images / links, индексы, триггер updated_at
```

Пустую тестовую базу можно просто удалить — при следующем запуске создастся заново
с этой схемой. Обновление проекта не требует удаления базы: новые шаги (002, 003, …)
накатываются сами, повторный запуск ничего не меняет.

## Настройки SQLite

| PRAGMA | Значение | Зачем |
|--------|----------|-------|
| `journal_mode` | `WAL` | читатели не блокируют писателя — можно смотреть БД GUI-клиентом прямо во время сбора |
| `synchronous` | `NORMAL` | вставки на порядок быстрее; при падении процесса теряется максимум последняя транзакция, файлы-картинки при этом целы |
| `foreign_keys` | `ON` | `duplicate_of` и `run_id` действительно проверяются |
| `busy_timeout` | `10000` мс | вместо мгновенного `database is locked` соединение ждёт освобождения |
| `temp_store` | `MEMORY` | сортировки и временные индексы не пишутся на диск |
| `cache_size` | `-65536` (64 МБ) | индексы держатся в памяти при больших выборках |

WAL создаёт рядом `database.sqlite-wal` и `-shm` — это нормально, удалять их не нужно.

## Структура БД

### Таблица `runs` — прогоны (crawl sessions)

| Поле | Тип | Смысл |
|------|-----|-------|
| `run_id` | INTEGER PK | тот же номер, что у папки `raw_run/run_…` |
| `status` | TEXT | `running` / `finished` / `failed` (браузер упал или запуск прервали) / `deleted` |
| `url`, `out_dir`, `all_dir` | TEXT | что и куда собирали |
| `parser_version` | TEXT | версия парсера — видно, чем именно собрана каждая картинка |
| `started_at`, `finished_at` | TEXT (UTC) | время прогона |
| `saved`, `skipped_duplicates`, `skipped_empty`, `capture_errors` | INTEGER | итоги |
| `metadata_json` | TEXT | место для редких полей |

### Таблица `images` — по строке на найденный URL картинки

Полный список полей — в разделе «Поля» ниже и в `code/collector/parser/db/migrations.py`.
Ключевые группы:

```text
идентификация     image_id, source_type, domain, page_domain, image_domain,
                  source_url, source_url_key, page_url, page_title, run_id
файл              path, format, file_size, width, height,
                  color_mode, frame_count
дедупликация      sha256, phash, phash_algo, duplicate_of
скачивание        discovered_at, downloaded_at, download_status, download_attempts,
                  http_status, error
HTTP              etag, last_modified
подписи           alt_text, title, caption
классификация     keep_status, reject_reason, reviewed_at, reviewed_by
ML                has_person, person_count, has_face, face_count,
                  quality_score, blur_score, aesthetic_score, embedding_path
служебные         metadata_json, created_at, updated_at
```

### Таблица `links` — очередь страниц сайта

Отдельная сущность, не картинки. Три рабочих столбца, как в ТЗ, плюс служебные для уникальности и глубины:

| Поле | Тип | Смысл |
|------|-----|-------|
| `link_id` | INTEGER PK | как у фото: `MAX(link_id) + 1`, пропуски не заполняются |
| `url` | TEXT | найденный адрес страницы |
| `source_url` | TEXT | страница, на которой ссылка встретилась впервые |
| `status` | TEXT | `NULL` — очередь; `parsing` — сейчас; `failed` — вылет; `parsed` — готово |
| `url_key` | TEXT UNIQUE | нормализованный ключ (без www, без конечного `/`, без tracking) |
| `domain` | TEXT | page_domain найденного URL (без www); очередь сначала берёт свой домен |
| `depth` | INTEGER | на каком уровне ссылка найдена (исходный URL = 0, его ссылки = 1, …) |
| `discovered_at`, `parsed_at` | TEXT | когда нашли / когда обошли |

```sql
-- очередь своего сайта (NULL / parsing / failed)
SELECT url, source_url, depth, status FROM links
WHERE (status IS NULL OR status IN ('parsing', 'failed')) AND domain = 'example.com'
ORDER BY depth, link_id;

-- внешние: смотреть, только когда свой домен уже пуст
SELECT url, source_url, domain, depth FROM links
WHERE (status IS NULL OR status IN ('parsing', 'failed')) AND domain != 'example.com'
ORDER BY depth, link_id;

-- сейчас в работе / застрявшие после kill
SELECT url, source_url FROM links WHERE status = 'parsing';

-- вылетевшие (повторятся в следующем запуске)
SELECT url, source_url FROM links WHERE status = 'failed';

-- уже обойдённые страницы
SELECT url, source_url, domain FROM links WHERE status = 'parsed';
```

## Принятые решения

**Уникальность URL.** Уникален нормализованный ключ `source_url_key`
(`UNIQUE INDEX idx_images_source_url_key`). Нормализация: протокол отбрасывается
(`http`/`https` отдают один файл), `www.` снимается, fragment выбрасывается,
tracking-параметры (`utm_*`, `fbclid`, `gclid`, …) вычищаются, остальные параметры
сортируются. Значимые параметры вроде `?w=1200` сохраняются — они меняют отдаваемый
файл. Домен в ключ входит, поэтому отдельный составной ключ `(domain, source_url)`
не нужен. Повторная встреча того же URL делает `UPDATE`, а не второй `INSERT`;
`discovered_at` и `created_at` при этом не перезаписываются.

**SHA-256 без `UNIQUE`.** Индекс есть, ограничения нет — сознательно. Один и тот же
файл часто лежит на нескольких URL (CDN, зеркала, репосты), и знание «этот URL отдаёт
то же содержимое» само по себе ценно. Поэтому копия сохраняется отдельной строкой
с `duplicate_of` на оригинал и `keep_status = 'reject'`, `reject_reason = 'duplicate'`,
но **второй файл на диск не пишется** — `path` указывает на уже имеющийся файл.
С `UNIQUE(sha256)` пришлось бы либо терять URL, либо ловить исключения на каждой вставке.

**Статусы скачивания.** У дубликата свой статус, а не `downloaded`:

| `download_status` | Что значит |
|-------------------|------------|
| `pending` | URL найден, ещё не качали |
| `downloading` | попытка в процессе |
| `downloaded` | файл скачан и лежит по `path` — **своя** копия |
| `duplicate` | байты получены, но совпали по `sha256` с уже сохранённым файлом: своей копии нет, `path` ведёт на оригинал, `downloaded_at` пуст |
| `failed` | не скачалось (см. `http_status`, `error`) |
| `skipped` | сервер ответил не картинкой (например `text/html` на URL с `.jpg`) |
| `deleted` | файл убран с диска, метаданные сохранены |

Поэтому «сколько у меня реально файлов» — это `WHERE download_status = 'downloaded'`,
а не `COUNT(*)`. Дубликаты не теряются даже внутри одного прогона: второй адрес того же
файла попадает в БД отдельной строкой со `duplicate_of`. А повторная встреча **того же**
URL (в том же прогоне или при перекраулинге страницы) дубликатом не считается — строка
для него уже есть, и она остаётся `downloaded`.

**pHash.** Заполняется отдельным проходом (`--enrich-phash`), в момент сбора остаётся
`NULL`. Алгоритм — dHash 8×8 (64 бита, hex), он ловит ресайз, перекодирование и смену
качества и не требует numpy. Название алгоритма пишется в `phash_algo`, так что при
смене алгоритма старые значения не превратятся в мусор. `--link-duplicates` связывает
одинаковые хэши (группы считает SQLite по индексу, в память ничего не грузится);
для «похожих, но не идентичных» — `link_phash_duplicates(images, max_distance=N)`
из `code/collector/parser/enrich.py`, он сравнивает расстояние Хэмминга в Python.

**`keep_status` вместо удаления.** Ненужная картинка получает `reject` и причину,
запись остаётся. Иначе один и тот же плохой URL будет скачиваться в каждом следующем
прогоне, а история решений потеряется. Причины (`reject_reason`) — обычный `TEXT`:
новые значения не требуют миграции.

**Физического удаления нет вообще.** `DELETE` не используется ни в одном месте кода.
Даже `--delete-run`, который убирает файлы с диска, только переводит строки
в `download_status = 'deleted'`.

**Циклы в `duplicate_of`.** `mark_duplicate` сначала идёт по цепочке до корня
(`resolve_original`) и ссылается только на него, ссылку на саму себя игнорирует,
а обход ограничен по числу шагов — цикл не построится даже после ручных правок.

**Транзакции.** По умолчанию каждая картинка и каждая порция ссылок пишутся
сразу (`--db-batch-size` 1): файл на диск с `fsync`, строка в SQLite в той же
операции `add`. Обрыв прогона не теряет уже найденное. Больший `--db-batch-size`
копит строки в `ImageStore` и пишет пачку внутри одного `BEGIN IMMEDIATE`
(быстрее, но при падении можно потерять хвост пачки). `flush()` вызывается
перед любой операцией, которой нужны свежие данные, и в конце прогона.
Ссылки со страницы попадают в `links` по мере скролла, а не только после
полного обхода страницы.

**Конкурентность.** Процесс один, но Playwright вызывает обработчик ответов из своего
потока, поэтому соединение открывается с `check_same_thread=False`, а все запросы
проходят через `RLock` — гонок нет. Плюс WAL и `busy_timeout`, чтобы внешний
GUI-клиент, открытый на этой же базе, не приводил к `database is locked`.
Пула соединений и отдельной очереди записи сознательно нет: для одного писателя
это лишняя сложность.

## Индексы

| Индекс | Ускоряет |
|--------|----------|
| `idx_images_source_url_key` (UNIQUE) | `WHERE source_url_key = ?` — «этот URL уже есть?», выполняется на каждой картинке |
| `idx_images_domain` | `WHERE domain = ?` и `GROUP BY domain` |
| `idx_images_page_url` | «все картинки с этой страницы» |
| `idx_images_sha256` (partial) | `WHERE sha256 = ?` — точные дубликаты; частичный, т.к. у ещё не скачанных строк `sha256 IS NULL` |
| `idx_images_download_status(download_status, download_attempts)` | `WHERE download_status = 'failed' AND download_attempts < 3` — очередь повторных попыток |
| `idx_images_keep_status` | `WHERE keep_status = 'keep'` — выборка датасета |
| `idx_images_downloaded_at`, `idx_images_created_at` | отчёты и выборки по периоду |
| `idx_images_dimensions(width, height)` | `WHERE width >= ? AND height >= ?` |
| `idx_images_run` | «всё, что принёс прогон N», и `--delete-run` |
| `idx_images_phash` (partial) | поиск визуально похожих |
| `idx_images_duplicate_of` (partial) | `WHERE duplicate_of IS NOT NULL` — разбор дубликатов |
| `idx_images_needs_phash`, `idx_images_needs_person`, `idx_images_needs_face` (partial) | очереди обогащения: `WHERE phash IS NULL`, `WHERE has_person IS NULL`. Частичные индексы сжимаются по мере обработки, поэтому «найди необработанное» не деградирует при десятках миллионов строк |

Индексов на редко используемые поля (`etag`, `alt_text`, `quality_score`) нет: они
замедлили бы вставку, а выигрыша не дали бы.

## Как посмотреть базу

**GUI.** Открываете файл и листаете таблицы как электронную таблицу:

- [DB Browser for SQLite](https://sqlitebrowser.org/) — бесплатный, macOS/Linux/Windows (`brew install --cask db-browser-for-sqlite`);
- [TablePlus](https://tableplus.com/) или [Beekeeper Studio](https://www.beekeeperstudio.io/) — если нужен более удобный редактор запросов;
- в Ubuntu: `sudo snap install sqlitebrowser` или `sudo apt install sqlitebrowser`.

**CLI.**

```bash
sqlite3 data/database/database.sqlite

.headers on
.mode column
.tables
SELECT COUNT(*) FROM images;
.quit
```

**Экспорт в CSV** (открывается в Excel, но Excel для работы с базой не нужен):

```bash
sqlite3 -header -csv data/database/database.sqlite \
  "SELECT image_id, domain, path, width, height FROM images WHERE keep_status='keep';" \
  > keep.csv
```

## Примеры запросов

```sql
-- все фотографии конкретного домена
SELECT * FROM images WHERE domain = 'example.com';

-- количество изображений по доменам
SELECT domain, COUNT(*) AS count
FROM images GROUP BY domain ORDER BY count DESC;

-- неудачные скачивания
SELECT source_url, http_status, error, download_attempts
FROM images WHERE download_status = 'failed';

-- URL, которые пора попробовать ещё раз
SELECT image_id, source_url FROM images
WHERE download_status = 'failed' AND download_attempts < 3;

-- подходящие фотографии
SELECT * FROM images WHERE keep_status = 'keep';

-- ещё не анализировались моделью
SELECT image_id, path FROM images WHERE has_person IS NULL;

-- дубликаты и их оригиналы
SELECT d.image_id, d.source_url, o.image_id AS original, o.path
FROM images d JOIN images o ON o.image_id = d.duplicate_of
WHERE d.duplicate_of IS NOT NULL;

-- сколько файлов реально лежит на диске
SELECT COUNT(*) FROM images WHERE download_status = 'downloaded';

-- сколько URL оказались дублями уже имеющихся файлов
SELECT COUNT(*) FROM images WHERE download_status = 'duplicate';

-- крупные картинки для датасета
SELECT path, width, height FROM images
WHERE keep_status <> 'reject' AND width >= 1024 AND height >= 1024
ORDER BY width * height DESC;

-- один файл, найденный по нескольким URL
SELECT sha256, COUNT(*) AS urls FROM images
WHERE sha256 IS NOT NULL GROUP BY sha256 HAVING urls > 1 ORDER BY urls DESC;

-- итоги прогонов
SELECT run_id, status, url, saved, skipped_duplicates, started_at FROM runs
ORDER BY run_id DESC;
```

## Обогащение данных

Схема рассчитана на дописывание информации спустя месяцы. Общий шаблон:

```sql
SELECT image_id, path FROM images WHERE has_face IS NULL;
-- … обработали файлы …
UPDATE images SET has_face = ?, face_count = ?, updated_at = ? WHERE image_id = ?;
```

В коде это `ImageRepository.iter_where()` (курсорная пагинация по `image_id`,
таблица не читается в память) + `update_ml()`. Готовый пример — `code/collector/parser/enrich.py`:

```bash
python main.py --enrich-phash       # phash там, где NULL
python main.py --enrich-page-title  # page_title с той же page_url, где он уже есть
python main.py --link-duplicates    # связать одинаковые phash через duplicate_of
```

## Архитектура кода

```text
code/collector/      сбор данных (то, что раньше лежало в корне)
  main.py
  parser/
    config.py          пути и файл БД (env-переменные, ничего не зашито)
    urls.py            нормализация URL и доменов, ключ уникальности
    imageinfo.py       размеры/формат/палитра и dHash из байтов (Pillow опционален)
    enrich.py          проходы обогащения (phash, связывание дубликатов)
    crawl.py           очередь страниц: свой page_domain целиком, потом внешние
    storage.py         запись файлов + буферизованная запись строк в БД
    browser.py         Playwright, скролл, сбор подписей из DOM, фиксация ошибок
    network_capture.py перехват image-ответов
    block/             запреты доменов, ссылок и regexp (data/database/block/)
    captcha/           детектор капчи и пауза / отдельное окно
    humanize/          неровный скролл, паузы, мышь по кривой
    db/
      connection.py    соединение, PRAGMA, вложенные транзакции
      migrations.py    версионированная схема
      models.py        ImageRecord и словари статусов
      repository.py    ImageRepository, LinkRepository, RunRepository — весь SQL только здесь
tests/               pytest, каждый тест на своей временной БД
```

SQL не разбросан по проекту: парсер вызывает методы репозитория, а не пишет запросы.

## Что происходит при сборе

```text
картинка обнаружена в Network
        ↓
тот же файл (sha256) уже сохранён —          → тот же URL?  → ничего не делаем,
в этом прогоне или в предыдущем?                              строка уже есть
                                             → другой URL?  → строка
                                                download_status='duplicate',
                                                duplicate_of → оригинал,
                                                path → файл оригинала,
                                                файл не дублируется
        ↓
файл пишется в data/collector/raw_all/, в data/collector/raw_run/run_N/ — жёсткая ссылка на него
(байты лежат на диске один раз; если ФС не умеет hardlink — честная копия)
        ↓
строка: download_status='downloaded', path, sha256, размеры, формат, etag/last_modified
        ↓
сбой перехвата (тело недоступно, HTTP 4xx/5xx) → строка download_status='failed'
с текстом ошибки: неудачи не теряются, их видно в БД.
Повторный 404 того же URL не понижает уже скачанную строку до failed.
        ↓
после скролла: alt/title/caption со страницы дописываются в БД
        ↓
догрузка srcset/ресайза — только удачные ответы; 404 спекулятивных URL в БД не пишутся
        ↓
страница открыта → status = parsing
        ↓
собрать <a href> (свой сайт и внешние) → таблица links, у каждой свой domain
        ↓
страница полностью разобрана → status = parsed
(контролируемый вылет → failed; kill процесса → остаётся parsing)
        ↓
есть unparsed с текущим page_domain? → открыть её
иначе — следующий внешний домен (тот же браузер)
```

## Важно

- Без `--crawl-depth` одна команда = **одна страница** (+ то, что догрузилось при скролле).
  С `--crawl-depth N` — сначала весь доступный исходный сайт, затем внешние ссылки, до N уровней.
- Картинки, которые страница не запросила, не появятся.
- Часть CDN не отдаёт оригинал по «очищенному» URL — тогда качество ограничено тем, что сайт отдаёт браузеру.
- Капчу и серьёзную антибот-защиту парсер не обходит. В `--headless` подставляется
  обычный desktop-User-Agent: без этого часть сайтов отвечает `403` на `HeadlessChrome`.
- Детекция лиц пока не реализована — под неё уже есть поля в БД.
- SVG не сохраняется: это логотипы и векторная графика, не фото.
