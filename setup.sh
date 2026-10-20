#!/usr/bin/env bash
# Установка и обновление photo-parser одной командой:  ./setup.sh [параметры]
#
#   1. находит Python 3.11–3.14 (предпочтительно 3.12);
#   2. берёт готовое окружение проекта (photo_parser, .venv или venv) или создаёт .venv;
#   3. обновляет в нём pip;
#   4. запускает  python main.py --upgrade "$@"  — библиотеки профиля, Chromium,
#      миграции баз, модели, самопроверка (на чистом компьютере — без копии баз).
#
# Повторный запуск безопасен: то же самое и для первой установки, и для обновления.
# Параметры передаются в --upgrade:  ./setup.sh --profile fast   ./setup.sh --skip-pull
# Ничего не ставится глобально: всё — внутри окружения проекта.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

say() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }

# версия интерпретатора подходит? (3.11–3.14)
python_ok() {
    "$1" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)' \
        >/dev/null 2>&1
}

python_version() {
    "$1" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || echo "?"
}

VENV=""
for name in photo_parser .venv venv; do
    candidate="$ROOT/$name/bin/python"
    if [ -x "$candidate" ]; then
        if python_ok "$candidate"; then
            VENV="$ROOT/$name"
            break
        fi
        say "[*] $name: Python $(python_version "$candidate") не подходит (нужен 3.11–3.14) — пропускаю"
    fi
done

if [ -z "$VENV" ]; then
    PYTHON=""
    for cmd in "${PHOTO_PARSER_PYTHON:-}" python3.12 python3.13 python3.11 python3.14 python3; do
        [ -n "$cmd" ] || continue
        if command -v "$cmd" >/dev/null 2>&1 && python_ok "$cmd"; then
            PYTHON="$(command -v "$cmd")"
            break
        fi
    done
    if [ -z "$PYTHON" ]; then
        die "не найден Python 3.11–3.14. Установите Python 3.12 (macOS: brew install python@3.12 \
или https://www.python.org/downloads/) и запустите ./setup.sh снова"
    fi
    VENV="$ROOT/.venv"
    say "[*] Создаю окружение $VENV (Python $(python_version "$PYTHON"))"
    "$PYTHON" -m venv "$VENV" || die "не удалось создать окружение $VENV"
fi

PY="$VENV/bin/python"
say "[*] Окружение: $VENV (Python $(python_version "$PY"))"

skip_deps=0
for arg in "$@"; do
    if [ "$arg" = "--skip-deps" ]; then
        skip_deps=1
    fi
done
if [ "$skip_deps" -eq 0 ]; then
    "$PY" -m pip install --disable-pip-version-check --quiet --upgrade pip \
        || say "[!] pip не обновился (нет сети?) — продолжаю с текущим"
fi

exec "$PY" "$ROOT/main.py" --upgrade "$@"
