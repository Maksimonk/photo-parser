#!/usr/bin/env bash
# Установка и обновление photo-parser одной командой:  ./setup.sh [параметры]
#
#   0. Linux (Ubuntu/Debian): проверяет системные пакеты — Python с venv, git, библиотеки
#      Chromium. Чего-то нет — печатает ОДНУ готовую команду  sudo apt-get install …
#      Сам sudo не делает (ничего глобально без явной просьбы); с  --system-deps  — делает:
#      apt-get и  sudo .venv/bin/python -m playwright install-deps chromium.
#   1. находит Python 3.11–3.14 (предпочтительно 3.12);
#   2. берёт готовое окружение проекта (photo_parser, .venv или venv) или создаёт .venv;
#   3. обновляет в нём pip;
#   4. запускает  python main.py --upgrade "$@"  — библиотеки профиля, Chromium,
#      миграции баз, модели, самопроверка (на чистом компьютере — без копии баз);
#      работающая служба systemd останавливается на время обновления и запускается снова.
#
# Повторный запуск безопасен: то же самое и для первой установки, и для обновления.
# Параметры передаются в --upgrade:  ./setup.sh --profile fast   ./setup.sh --skip-pull
# Коды выхода: как у --upgrade (0 / 1 / 2 / 3); 4 — нет системных пакетов (команда выше).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

say() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }

system_deps=0
skip_deps=0
for arg in "$@"; do
    case "$arg" in
        --system-deps) system_deps=1 ;;
        --skip-deps) skip_deps=1 ;;
    esac
done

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

PYTHON=""
if [ -z "$VENV" ]; then
    for cmd in "${PHOTO_PARSER_PYTHON:-}" python3.12 python3.13 python3.11 python3.14 python3; do
        [ -n "$cmd" ] || continue
        if command -v "$cmd" >/dev/null 2>&1 && python_ok "$cmd"; then
            PYTHON="$(command -v "$cmd")"
            break
        fi
    done
fi

# --- Linux: системные пакеты (только проверка; ставим лишь с --system-deps) -------------------
missing_pkgs=""
if [ "$(uname -s)" = "Linux" ] && command -v dpkg-query >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    # проверяет системный python3 (на Ubuntu он есть всегда), иначе — найденный выше
    probe="$(command -v python3 || true)"
    [ -z "$probe" ] && [ -n "$PYTHON" ] && probe="$PYTHON"
    [ -z "$probe" ] && [ -n "$VENV" ] && probe="$VENV/bin/python"
    if [ ! -f "$ROOT/code/collector/parser/sysdeps.py" ]; then
        :  # неполная копия проекта — проверять нечем
    elif [ -n "$probe" ]; then
        # список — в code/collector/parser/sysdeps.py (только стандартная библиотека)
        sysdeps_args=(missing)
        if [ -n "$VENV" ]; then
            sysdeps_args+=(--no-python)
        elif [ -n "$PYTHON" ]; then
            sysdeps_args+=(--python "$PYTHON")
        fi
        missing_pkgs="$("$probe" -I "$ROOT/code/collector/parser/sysdeps.py" "${sysdeps_args[@]}" || true)"
    elif [ -z "$VENV" ]; then
        missing_pkgs="python3 python3-venv"
        command -v git >/dev/null 2>&1 || missing_pkgs="$missing_pkgs git"
    fi
    if [ -n "$missing_pkgs" ]; then
        SUDO="sudo "
        [ "$(id -u)" = "0" ] && SUDO=""
        apt_cmd="${SUDO}apt-get update && ${SUDO}apt-get install -y --no-install-recommends $missing_pkgs"
        if [ "$system_deps" -eq 1 ]; then
            say "[*] Ставлю системные пакеты (--system-deps): $missing_pkgs"
            say "    \$ $apt_cmd"
            bash -c "$apt_cmd" || die "apt-get не поставил пакеты — повторите позже (сеть/зеркало?)"
            missing_pkgs=""
            if [ -z "$VENV" ] && [ -z "$PYTHON" ]; then
                for cmd in python3.12 python3.13 python3.11 python3.14 python3; do
                    if command -v "$cmd" >/dev/null 2>&1 && python_ok "$cmd"; then
                        PYTHON="$(command -v "$cmd")"
                        break
                    fi
                done
            fi
        else
            say ""
            say "[!] Не хватает системных пакетов: $missing_pkgs"
            say "    Поставьте их одной командой (нужен sudo; сам скрипт sudo не делает):"
            say ""
            say "      $apt_cmd"
            say ""
            say "    или запустите  ./setup.sh --system-deps  — сделает это сам (спросит пароль sudo)."
            say ""
        fi
    fi
fi

needs_python=0
if [ -z "$VENV" ]; then
    if [ -z "$PYTHON" ]; then
        needs_python=1
    elif ! "$PYTHON" -c 'import ensurepip, venv' >/dev/null 2>&1; then
        needs_python=1  # Ubuntu/Debian: модуль venv без пакета python3.X-venv не создаёт окружение
    fi
fi
if [ "$needs_python" -eq 1 ]; then
    if [ -n "$missing_pkgs" ]; then
        printf '[!] Без Python 3.11–3.14 с venv (и git) продолжать нельзя — выполните команду выше и запустите ./setup.sh снова\n' >&2
        exit 4
    fi
    die "не найден Python 3.11–3.14 с модулем venv. Установите Python 3.12 (macOS: brew install python@3.12 \
или https://www.python.org/downloads/; Ubuntu: sudo apt-get install python3 python3-venv) и запустите ./setup.sh снова"
fi
if ! command -v git >/dev/null 2>&1 && [ -n "$missing_pkgs" ]; then
    printf '[!] Нет git — выполните команду выше (или добавьте --skip-pull) и запустите ./setup.sh снова\n' >&2
    exit 4
fi

if [ -z "$VENV" ]; then
    VENV="$ROOT/.venv"
    say "[*] Создаю окружение $VENV (Python $(python_version "$PYTHON"))"
    "$PYTHON" -m venv "$VENV" || die "не удалось создать окружение $VENV"
fi

PY="$VENV/bin/python"
say "[*] Окружение: $VENV (Python $(python_version "$PY"))"

if [ "$skip_deps" -eq 0 ]; then
    "$PY" -m pip install --disable-pip-version-check --quiet --upgrade pip \
        || say "[!] pip не обновился (нет сети?) — продолжаю с текущим"
fi

code=0
"$PY" "$ROOT/main.py" --upgrade "$@" || code=$?

if [ -n "$missing_pkgs" ]; then
    say ""
    say "[!] Напоминание: не хватает системных пакетов (без них Chromium не запустится):"
    say "      $apt_cmd"
    say "    затем:  sudo $PY -m playwright install-deps chromium   (или ./setup.sh --system-deps)"
fi
exit "$code"
