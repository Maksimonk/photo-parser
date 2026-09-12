"""Списки доменов, ссылок и regexp, которые не нужно парсить.

Каталог: ``<data>/database/block/`` (не settings.json). Три текстовых файла,
один пункт на строку, комментарии с ``#``:

* ``domains.txt`` — домен и все его поддомены (``youtube.com`` → ``music.youtube.com``);
* ``urls.txt`` — точное совпадение страницы;
* ``patterns.txt`` — регулярные выражения Python.

Флаги ``allow_blocked_*`` живут в настройках:

* ``None`` и ``false`` — не парсить, только уведомление;
* ``true`` — парсить несмотря на список (уведомление всё равно будет).
"""

from .lists import (
    Blocklist,
    apply_blocklist_assignment,
    domain_covers_host,
    format_blocklist_lines,
    format_blocklist_value,
    normalize_listed_domain,
    normalize_listed_pattern,
    normalize_listed_url,
)
from .policy import BlockHit, BlockPolicy, load_policy, notify_blocked
from .store import (
    blocklist_path,
    ensure_blocklist_file,
    load_blocklist,
    save_blocklist,
)

__all__ = [
    "BlockHit",
    "BlockPolicy",
    "Blocklist",
    "apply_blocklist_assignment",
    "blocklist_path",
    "domain_covers_host",
    "ensure_blocklist_file",
    "format_blocklist_lines",
    "format_blocklist_value",
    "load_blocklist",
    "load_policy",
    "normalize_listed_domain",
    "normalize_listed_pattern",
    "normalize_listed_url",
    "notify_blocked",
    "save_blocklist",
]
