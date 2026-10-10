# NIGHT_LOG — ночной прогон 2026-10-11

Хронологический журнал. При перезапуске читать первым и продолжать с последней записи.

## 0. Git setup (01:19 локально, 22:19 UTC 2026-10-10)

```text
$ git rev-parse --is-inside-work-tree
true
$ git status
On branch claude/scraper-hardening-face-analysis-611625
nothing to commit, working tree clean
$ git branch --show-current
claude/scraper-hardening-face-analysis-611625
$ git remote -v
origin  https://github.com/Maksimonk/photo-parser.git (fetch)
origin  https://github.com/Maksimonk/photo-parser.git (push)
$ git log --oneline -n 20
6830e6e 15.09.2026
b9fb3ac 4th commit
75fe638 third commt
e168613 third commt
8d64961 second commit
f4ae306 Initial commit
8748014 checkpoint before checking out main
```

- Рабочее дерево — git worktree, созданный приложением (ветка `claude/scraper-hardening-face-analysis-611625`).
- Незакоммиченных изменений пользователя нет → ветка `pre-night/*` не нужна.
- Тег старта: `night-start-2026-10-11-0119` → `6830e6e`.
- Рабочая ветка: `night/2026-10-11` (создана от `6830e6e`).

## 0.1 Окружение

- Python 3.12.13 (`/opt/homebrew/bin/python3.12`), venv `.venv/` в корне проекта.
- pip через прокси песочницы падает на проверке TLS (`OSStatus -26276`), помогает
  `pip install --use-deprecated=legacy-certs` (берёт certifi).
- Chromium для тестов: `PLAYWRIGHT_BROWSERS_PATH=.venv/ms-playwright`
  (`chromium-headless-shell` 1243 = Chrome 153). Ничего не ставится вне проекта.
- Песочница Seatbelt: (1) запрещает bind локальных портов (EPERM) — тесты дашборда и
  локальный fixture-сервер; (2) Chromium падает SIGTRAP. Поэтому полный набор тестов
  и браузерные E2E гоняются с выключенной песочницей команды (всё равно только внутри
  каталога проекта). Тесты, которым нужен порт/браузер, сами пропускаются, если среда
  этого не позволяет.
- Базовая линия тестов: **311 passed** (вне песочницы); в песочнице 298 passed,
  13 упали только из-за bind порта.
- Модели лиц доступны для скачивания (opencv_zoo YuNet 232 KB проверен).

## Итерации

