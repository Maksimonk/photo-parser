# MORNING_REPORT — ночь 2026-10-11

Ветка **`night/2026-10-11`**, старт — тег **`night-start-2026-10-11-0119`** (`6830e6e`).
В `main` ничего не вливалось, PR не открывались. Все пункты ниже проверены тестами;
где что-то не проверено — сказано прямо.

## Коротко

* **Сбор переживает что угодно.** Ctrl+C, `kill`, `kill -9`, падение браузера,
  кончившийся диск — повторный запуск той же командой продолжает с места обрыва.
  Доказано crash-тестом: 5 случайных `SIGKILL` всей группы процессов → итог
  совпал с прогоном без обрывов, `verify` чистый (см. «Доказательство»).
* **Одна команда:** `python -m scraper run|resume|status|retry-failed|verify|sweep|migrate|analyze|export`.
* **Быстрее:** страница с `--fast` — 5,1 с (p50 на сайте-фикстуре; исходно было 33,6 с),
  на живой Wikipedia — 7–8 с. До 16 браузеров параллельно над одной очередью:
  140 страниц/мин против 11 у одного, картинок ровно столько же при любой конкуренции.
* **Анализ лиц** (OpenCV YuNet + SFace, без LLM): детекция, метрики качества,
  группировка по людям, лучший кадр на человека → `export/best/`. Тоже прерываемый.
* **Тесты:** 541 зелёный (27 из них гоняют настоящий Chromium по локальному сайту-фикстуре)
  + медленный crash-тест. CI ставит Chromium и не даёт E2E тихо пропуститься.

## Что сделано

### Фаза 1 — аудит
`AUDIT.md`: 170 находок с файлами и строками, приоритетами P0–P2; замер исходной
скорости. `BACKLOG.md` — план по фазам.

### Фаза 2 — страховочная сетка
* Офлайн-сайт-фикстура (`tests/fixture_site.py`): галереи, бесконечная лента,
  srcset/picture, lazy-атрибуты, cookie-баннеры с обманками, капча-заглушки, 404/429/503,
  битые/обрезанные/огромные/крошечные картинки, редиректы, ловушки для обходчика.
* E2E через настоящий Chromium; изоляция данных в тестах (тест никогда не трогает `data/`).

### Фаза 3 — надёжное хранение и один CLI
* Файлы по содержимому `raw_all/ab/cd/<sha256>.<ext>`, реестр `image_files`, запись
  строки + связи дубликата + файла одной транзакцией; проверка картинки (сигнатура,
  декодирование, обрезанность, размер, минимальная сторона), pHash при захвате.
* Очередь страниц как очередь заданий: аренда (владелец host:pid + срок), попытки
  подряд → `dead` после 3, повтор с паузой только для временных сбоев, честные
  статусы `gone`/`captcha`/`robots`/`dead`.
* Прогоны: атомарная выдача номера, heartbeat, сверка «зависших» после `kill -9`.
* Миграции 008–012, вперёд-только, атомарные, с автокопией базы перед миграцией и
  защитой от слишком новой схемы. `migrate --dry-run` — на копии.
* `verify` (только чтение, `--hash`), `sweep` (сироты → карантин, не удаление).
* Блокировка «один сборщик на датасет»; дашборд больше никогда не убивает сбор.

### Фаза 4 — краевые случаи
* DOM-добор по спецификации: `srcset`/`sizes`/`<picture>`, `data-src`/`data-lazy`…,
  `og:image`, `<noscript>`, фоновые картинки; потолок очереди кандидатов.
* Cookie-баннер — только точная надпись внутри баннера (обманки в формах не нажимаются);
  модалки закрываются; возрастные барьеры не подтверждаются.
* robots.txt по RFC 9309 (кэш в `sites`), `Crawl-delay`; капча не обходится:
  сильный признак → пауза домена, слабый → короче.
* Ловушки обходчика (календари, бесконечные параметры), битые href.
* Сторож страницы и браузера: зависание/падение → перезапуск, страница повторяется.
* Мало места на диске → мягкая остановка до порчи данных.

### Фаза 4b — скорость
* Медленная часть (браузер) и быстрая (HTTP-загрузчик на httpx, очередь `downloads`)
  разделены и идут параллельно; каждый URL качается один раз навсегда.
* `--workers N` — N процессов-браузеров над одной SQLite-очередью; на домене
  одновременно не больше одной страницы.
* Темп по домену AIMD (сохраняется между прогонами), `Retry-After`, `Crawl-delay`.
* Метрики прогона: страниц/мин, p50/p95 времени страницы, пик памяти браузера,
  итоги загрузчика, темп по доменам — в `python -m scraper status`.
* `--fast`: без фиксированных пауз, ожидание по факту сети страницы.
* Найдено профилированием под конец ночи: ожидание «тишины» страницы считало и
  загрузки фонового загрузчика, поэтому браузер ждал зря → исправлено (`a219b89`),
  страница стала примерно вдвое быстрее.
* Найдено живой проверкой (2 страницы Wikimedia): догадки «оригинала» на
  `thumb.wikimedia.org` всегда получали HTML — 34 из 81 запроса впустую. Теперь после
  5 промахов без попаданий хост в этом прогоне не гадается (`44f7237`, D-014):
  20 запросов не отправлены, итог тот же.
* Подробно, с таблицами и рекомендациями — **`SPEED.md`**.

### Фаза 5 — анализ лиц (без LLM)
`analysis.sqlite` рядом с базой, очередь `analysis_jobs` с арендами; префильтр
(размер, почти-дубликаты), YuNet-детекция, метрики качества (поза с учётом наклона,
резкость LoG, разрешение, экспозиция, глаза, перекрытие, центрирование), SFace-эмбеддинги,
кластеризация по среднему косинусу, лучший кадр → `export/best/<person>.jpg` +
`manifest`. Модели скачиваются явно (`python -m scraper models download`, sha256).
Ревью тремя «линзами» нашло 7 P1 и 14 P2 — все исправлены с тестами. Подробнее — `ANALYSIS.md`.

### Фаза 6 — LLM
Только документ: `LLM_INTEGRATION_PROPOSALS.md`. В коде LLM нет.

## Что удалено и почему

Только то, на что не было ни одной ссылки в коде, тестах и скриптах (проверено grep,
затем полный прогон тестов; `83933d2`):

* `browser.py`: псевдонимы с «Instagram» в имени (`MAX_INSTAGRAM_*`,
  `INSTAGRAM_*_PAUSE_MS`, `_MARK_INSTAGRAM_NEXT_JS`, `is_instagram_story_open_label`,
  `open_instagram_story_viewer`, `advance_instagram_slides`) — дубли общих функций для
  соцсетей; код теперь вызывает `advance_social_slides` напрямую.
* `browser.capture_page_images` — третья точка входа с собственным набором умолчаний,
  никем не вызывалась (работают `run_capture` и `python -m scraper`).
* `db/repository.py`: `ImageRepository.find_by_phash`, `ImageRepository.recent`,
  `LinkRepository.recent`, `BlockedAttemptRepository.recent` (`RunRepository.recent`
  оставлен — им пользуется дашборд).
* `settings.current_setting_value`, `analysis_db.analysis_schema_version`,
  `Blocklist.matches_domain`, `format_blocklist_value`, `db.models.SOURCE_TYPES`,
  `humanize.pointer._clamp`.
* Поведение: дашборд больше не убивает идущий сбор; молчаливый откат детектора лиц
  на Haar убран (теперь понятная ошибка и подсказка `models download`).

Оставлены сознательно: `find_by_sha256`, `mark_deleted`, `instagram_highlight_id` —
ими пользуются тесты и внешний код.

## Что осталось (см. `BACKLOG.md`)

* P2: E2E медленные (~6 с/тест) — общий браузер на сеанс pytest.
* P2: `--recluster` пишет персоны и лучший кадр двумя транзакциями (выгрузка от этого не зависит).
* P2: дашборд грузит всю таблицу в Python для фильтров — на миллионах строк перенести в SQL.
* P2: `errors.log` без ротации.
* P2: крупные `data:`-картинки и закрытый shadow DOM не собираются.
* P2: 5 старых замечаний ruff (`zip` без `strict`, lambda) — CI ruff не запускает.
* Наблюдать: один раз за ночь упал неизвестный тест полного прогона, повторы зелёные.

## Известные риски

* **Реальные сайты тяжелее фикстуры.** Скорость и память измерены на локальном сайте;
  на тяжёлых JS-сайтах Chromium берёт 1–2 ГБ — поэтому рекомендация 4 воркера, а не 16.
* **Живая проверка была минимальной** (две страницы Wikimedia, глубина 0, дважды; robots.txt, 0 ответов 429/503) — поведение на соцсетях
  (Instagram и т. п.) этой ночью не проверялось, чтобы не нарушать их правила.
* **Миграция вашей настоящей базы не запускалась** — я её не трогал. Перед первым
  запуском новой версии на `data/` сделайте `migrate --dry-run` (см. ниже); копия базы
  делается автоматически.
* `--fast` отключает «человеческие» паузы — для соцсетей и капризных сайтов оставляйте
  профиль по умолчанию.

## Команды

```bash
# ветка уже выписана в worktree — смотреть и запускать можно оттуда
cd ~/Code/photo-parser/.claude/worktrees/scraper-hardening-face-analysis-611625
source ~/Code/photo-parser/photo_parser/bin/activate      # ваш venv из README
pip install -r requirements.txt -r requirements-dev.txt   # новое: httpx и др.
playwright install chromium

# тесты (без медленного crash-теста); E2E нужен локальный порт и Chromium
python -m pytest -m "not slow"
python -m pytest -m slow                    # crash-тест: 5×SIGKILL

# ваша база. data/ ищется относительно текущей папки, поэтому из worktree
# на настоящие данные указываем явно. --dry-run работает на копии базы.
export PHOTO_PARSER_DATA_DIR=~/Code/photo-parser/data
python -m scraper migrate --dry-run
python -m scraper migrate                   # перед миграцией база копируется в database/backups/
python -m scraper verify

# сбор и продолжение после обрыва
python -m scraper run https://example.com/gallery --depth 1 --workers 4
python -m scraper run                       # продолжить
python -m scraper status

# анализ лиц
pip install -r requirements-analysis.txt
python -m scraper models download
python -m scraper analyze
python -m scraper export
```

## Исправлено после ночи (по проверке на ваших данных)

* `migrate --dry-run` сливал WAL в оригинальный `database.sqlite` при закрытии
  соединения (данные те же, байты другие). Теперь оригинал открывается в `mode=ro`,
  копия — во временном каталоге системы; на ваших данных проверено: sha256 файла и
  список каталога до и после совпадают.
* `status` и `verify` (и `sweep` без `--apply`) молча **мигрировали** старую базу.
  Теперь только чтение: на старой схеме — понятное сообщение «сначала migrate».
* Недоступный на запись `activity.log` ронял команду после уже сделанной работы —
  теперь журнал best-effort.

## Нужно решение человека

1. **robots.txt для явных URL.** Сейчас ссылки, найденные обходом, robots.txt
   подчиняются, а URL, который вы сами дали в команде, открывается всегда (с
   предупреждением в журнале); `--ignore-robots` отключает проверку целиком. Оставить
   так или запрещать и явные? (D-009)
2. **Формат времени в старых колонках** (`dd.mm.yyyy …`) не сортируется в SQL. Новые
   колонки — epoch. Переводить старые нужно миграцией + правкой дашборда.
3. **IDN / percent-encoding в ключе URL** — нормализация изменит ключи старых строк;
   нужна миграция с пересчётом и слиянием дублей.
4. **Cookie-баннер: «принять» или «отклонить».** Сейчас нажимается только точная
   надпись согласия внутри баннера (так сайт показывает контент). Политика
   «всегда отклонять» вежливее, но часть сайтов тогда не показывает галереи. (D-010)
5. **Отправлять ли фото во внешние LLM** — предложения и риски в
   `LLM_INTEGRATION_PROPOSALS.md`; без вашего решения ничего не подключено.
6. **Оригиналы Wikimedia.** Миниатюры теперь на `thumb.wikimedia.org`; правило
   «`thumb.…/thumb/…/NNNpx-x.jpg` → `upload.…/x.jpg`» дало бы полноразмерные файлы
   (часто десятки МБ). Сейчас не добавлено — общий выключатель догадок (D-014) просто
   перестаёт гадать на этом хосте. Нужны ли оригиналы такого размера?
   **Решено: качать** — правило добавлено (D-014).

## Доказательство устойчивости (crash-тест)

Финальный прогон на последнем коде (`scripts/crash_test.py --kills 5`, локальный
сайт-фикстура, глубина 1, 21 страница):

1. Эталон: тот же обход без обрывов → 81,5 с, код 0.
2. Обход с нуля, 5 раз `SIGKILL` всей группы процессов в случайный момент (через
   4,4 / 17,3 / 15,7 / 6,6 / 10,9 с), после каждого — запуск той же командой.
3. Сравнение: статусы ссылок, набор файлов по sha256, строки картинок — **совпали**
   (расхождений 0). `verify` чистый в обоих: 109 картинок = 109 файлов, ни одной
   страницы в `parsing`, ни одного «висящего» прогона; 5 оборванных прогонов честно
   помечены `interrupted` («владелец процесса не найден»).

Повторить: `python scripts/crash_test.py --kills 5` (или `pytest -m slow`). За ночь
crash-тест гонялся 4 раза и один раз нашёл настоящую ошибку (случайные `blob:` URL
плодили строки) — исправлена; бенчмарк нашёл ещё одну (недокачанные аренды загрузчика).

## Коммиты

50 коммитов от `night-start-2026-10-11-0119` (в хронологическом порядке; последний коммит с этим отчётом — сверху ветки):

```
f308423 chore: overnight state files and gitignore for local artifacts
48adbae docs(audit): phase 1 audit report, measured baseline speed, prioritized backlog
0eecd41 test(fixtures): offline fixture site with representative page types and HTTP/image edge cases
ad5f81b test: real-browser E2E safety net, isolated test env, CI installs Chromium
1e4bacf refactor(storage): content-addressed files, validated images, single-transaction writes, schema v12
3223fe6 chore(analysis): ignore model weights and exports, add analysis requirements
51eace9 feat(analysis): migration 002 with face pipeline tables and job queue
3c4146c feat(analysis): config, model registry, single-instance lock and job queue
2f098f8 feat(analysis): read-only collector source, decoding, near-dup index, detectors, quality metrics
bb83d03 feat(analysis): SFace embeddings, identity clustering and best-shot selection
cb1b185 feat(analysis): resumable pipeline runner, best-shot export and CLI hooks
e4f6814 fix(analysis): recluster only embeddings of one model dimension
30c2d25 test(analysis): job queue, quality metric and clustering unit tests
351a417 test(analysis): end-to-end pipeline, prefilter and CLI tests with fake models
cbba7fe test(analysis): real YuNet/SFace integration on public-domain NASA portrait
7f3504c test(analysis): SIGKILL a worker mid-detection and finish with the same command
7da9798 docs(analysis): describe face analysis pipeline, metrics, thresholds and limits
f8fde7d fix(analysis): keep readable images with broken EXIF instead of decode_error
78bcc61 feat(queue): job-queue semantics for links, run ownership, graceful stop, browser crash recovery
111cd8e perf(analysis): 16-bit multi-index for near-dups and amortized centroid growth
4fdada5 chore(analysis): silence OpenCV 5 graph-engine warnings while loading models
383dfff fix(analysis): create models under the instance lock and copy caller config
b0496d9 feat(cli): python -m scraper run|resume|status|retry-failed|verify|sweep|migrate|import
ed3dbc3 test(crash): SIGKILL-at-random-points crash test; proportional captcha domain pause
1ecad04 docs: backlog and interim morning report
fdaf1c4 feat(capture): spec-compliant DOM image discovery
69f98ed Merge branch 'worktree-wf_55e02e23-886-1' into night/2026-10-11: face-analysis pipeline (phase 5)
6eb69ad feat(capture): consent/modal handling, robots.txt, per-domain AIMD throttle, crawl traps
757fb84 feat(download): persistent downloads queue with a threaded HTTP downloader
767a1fb fix(cli): load .env and honour --db for analyze/export/models
b1d8059 fix(analysis/jobs): spend an attempt only on the job that actually starts
878569a fix(capture): ignore blob:/data: responses (random per-visit URLs broke idempotency)
2982bb9 fix(analysis): keep analyze --json stdout pure JSON
e8fea3e feat(metrics): page time p50/p95 and browser memory in run stats; atomic content ownership
247a218 Merge branch 'fix/analysis-review' into night/2026-10-11: first analysis review fixes
010403b fix(analysis/cluster): incremental assignment uses mean pairwise cosine like recluster
fe29667 fix(analysis/sync): follow moved files, revive missing ones, retire deleted sources
ee7db1d fix(analysis/export): fall back to the next readable face, current paths, crash-safe
4ebf7c8 fix(analysis/quality): pitch-aware yaw, noise-robust LoG sharpness
1ed7fb6 fix(analysis): near-dup canonical is the largest match; bit-depth aware 16/32-bit decode
5306768 fix(analysis/models): clear errors for corrupt weights and unavailable Haar, no silent Haar fallback
d5f97e2 feat(workers): python -m scraper run --workers N over one SQLite queue
c903007 docs: README section for python -m scraper; LLM integration proposals (phase 6)
c6c9d29 fix(download): no orphaned leases at the end of a run
a219b89 perf(browser): page quiet/scroll detection ignores background downloads
965dd75 docs(speed): worker scaling benchmark script and SPEED.md
83933d2 refactor: remove dead code found by the audit (0 references)
44f7237 feat(download): stop guessing originals on hosts where guesses never hit
aa0c8ec docs: final morning report, live check and post-fix benchmark in SPEED.md
0b3c5dd docs(report): attribute the downloader lease bug to the benchmark
```

## Статус push

* `night/2026-10-11` запушена в `origin` обычным fast-forward (последний push:
  `d5f97e2..0b3c5dd`, затем коммит с этим отчётом). Ни одного force-push, история не
  переписывалась.
* Тег `night-start-2026-10-11-0119` → `6830e6e` есть на `origin`.
* `main` не тронут; PR не открывались; ветки и теги не удалялись.
* Локально остались служебные worktree агентов (`wf_55e02e23-886-1`,
  `wf_66ea8af7-267-1` / ветка `fix/analysis-review`) — их работа уже влита в ночную
  ветку; удалять не стал (правило «не удалять ветки»). Убрать можно так:
  `git worktree remove .claude/worktrees/wf_55e02e23-886-1` (и второй), ветки — по желанию.

## Как посмотреть и влить (сам я не вливал)

```bash
git fetch origin
git log --oneline night-start-2026-10-11-0119..origin/night/2026-10-11
git diff --stat night-start-2026-10-11-0119..origin/night/2026-10-11

# посмотреть в работе, не трогая main
git switch night/2026-10-11

# влить, когда решите (через PR или локально)
git switch main
git merge --no-ff night/2026-10-11
```
