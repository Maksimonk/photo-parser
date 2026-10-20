#!/usr/bin/env bash
# macOS: двойной щелчок в Finder — установка или обновление photo-parser (то же, что ./setup.sh).
cd "$(dirname "$0")" || exit 1
code=0
./setup.sh "$@" || code=$?
echo
if [ "$code" -eq 0 ]; then
    echo "Готово. Запуск: в Терминале в этой папке — <окружение>/bin/python main.py (путь окружения выше)"
else
    echo "Закончилось с кодом $code — подробности выше и в data/database/upgrade.log"
fi
read -r -p "Enter — закрыть окно " _ || true
exit "$code"
