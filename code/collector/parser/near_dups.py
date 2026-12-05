"""Дополнительная проверка дублей по всем фото одного сайта (D-128): то же фото другим размером
или другим сжатием — вторая копия файла не нужна.

sha256 ловит только побайтно одинаковые файлы. Сайт отдаёт одно фото в нескольких размерах (srcset,
превью и крупное, ``?w=600`` и ``?w=1200``) — байты разные, sha256 разный. Здесь, перед записью нового
файла (``ImageStore._add``, после проверки sha256):

* кандидаты — фото того же сайта (``images.domain``) со своим файлом, у которых dHash (64 бита, уже
  посчитан при проверке байтов) отличается не больше чем на ``MAX_DISTANCE`` бит. Поиск — по индексу
  ``phash``: список «тот же хэш и все хэши в 1–2 битах от него», без перебора всех фото сайта;
* пропорции те же (±``ASPECT_TOLERANCE``): обрезанное превью — не дубль;
* подтверждение по пикселям: обе картинки уменьшаются до 32 × 32 в оттенках серого — средняя разница
  не больше ``MAX_MEAN_DIFF`` и ни один из 16 квадратов 8 × 8 не отличается больше ``MAX_BLOCK_DIFF``.
  Одно фото в двух размерах так совпадает, разные снимки на одинаковом фоне (паспортные фото) — нет;
* новое фото не крупнее найденного → строка-дубль со ссылкой на найденное (как повтор по sha256: файла
  нет, путь и sha256 — найденного, чтобы анализ не разобрал один файл дважды); крупнее → сохраняется как
  обычно, найденное остаётся на месте (его потом сведёт анализ дублей).

Старые проверки (sha256, повтор адреса, дубли анализа) не меняются: эта — ещё одна, и она ничего не
удаляет. Выключить: ``PHOTO_PARSER_NEAR_DUPS=0``.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Any, Optional

# dHash отличается не больше чем на столько бит (одно фото в двух размерах — обычно 0–2)
MAX_DISTANCE = 2
# пропорции: ширина/высота отличаются не больше чем на эту долю
ASPECT_TOLERANCE = 0.02
# сравнение по пикселям: серые 32 × 32, разница 0…255
THUMB_SIDE = 32
MAX_MEAN_DIFF = 4.0
MAX_BLOCK_DIFF = 10.0
# кандидатов из базы и сколько из них сравнивать по пикселям
QUERY_LIMIT = 16
COMPARE_LIMIT = 3
# почти однотонная картинка (dHash почти из одних нулей или единиц) — хэш ничего не различает
MIN_BITS, MAX_BITS = 6, 58
ENV_SWITCH = "PHOTO_PARSER_NEAR_DUPS"


def enabled() -> bool:
    return os.environ.get(ENV_SWITCH, "") != "0"


@dataclass
class Match:
    """Найденное похожее фото того же сайта."""

    row: Any                 # строка images найденного (sqlite3.Row или dict)
    distance: int            # бит dHash
    mean_diff: float         # средняя разница пикселей 32 × 32
    block_diff: float        # худший квадрат 8 × 8
    new_area: int
    old_area: int

    @property
    def new_not_larger(self) -> bool:
        return self.new_area <= self.old_area


def neighbors(phash: str, max_distance: int = MAX_DISTANCE) -> list[str]:
    """Хэш и все хэши не дальше ``max_distance`` бит от него (hex, как в ``images.phash``)."""
    try:
        value = int(phash, 16)
    except (TypeError, ValueError):
        return []
    width = max(16, len(phash))
    bits = width * 4
    out = [f"{value:0{width}x}"]
    if max_distance >= 1:
        for i in range(bits):
            out.append(f"{value ^ (1 << i):0{width}x}")
    if max_distance >= 2:
        for i in range(bits):
            for j in range(i + 1, bits):
                out.append(f"{value ^ (1 << i) ^ (1 << j):0{width}x}")
    return out


def informative(phash: str) -> bool:
    """dHash почти однотонной картинки (почти все биты одинаковые) не сравниваем: ложные совпадения."""
    try:
        ones = bin(int(phash, 16)).count("1")
    except (TypeError, ValueError):
        return False
    return MIN_BITS <= ones <= MAX_BITS


def distance(left: str, right: str) -> Optional[int]:
    try:
        return bin(int(left, 16) ^ int(right, 16)).count("1")
    except (TypeError, ValueError):
        return None


def same_aspect(w1: Optional[int], h1: Optional[int], w2: Optional[int], h2: Optional[int]) -> bool:
    if not (w1 and h1 and w2 and h2):
        return False
    a, b = float(w1) / float(h1), float(w2) / float(h2)
    return abs(a - b) <= ASPECT_TOLERANCE * max(a, b)


def candidates(db: Any, *, domain: str, phash: str, limit: int = QUERY_LIMIT) -> list[Any]:
    """Фото сайта ``domain`` со своим файлом и dHash в пределах ``MAX_DISTANCE`` (по индексу phash)."""
    near = neighbors(phash)
    if not near or not domain:
        return []
    marks = ",".join("?" * len(near))
    # «+» перед domain и download_status — не брать их индексы: самый избирательный здесь phash
    return list(db.query_all(
        "SELECT image_id, path, source_url, source_url_key, format, width, height, sha256, phash, file_size "
        f"FROM images WHERE phash IN ({marks}) AND phash IS NOT NULL AND +domain = ? "
        "AND +download_status = 'downloaded' AND path IS NOT NULL AND sha256 IS NOT NULL "
        "ORDER BY image_id LIMIT ?",
        (*near, domain, int(limit)),
    ))


def thumb(source: Any) -> Optional[bytes]:
    """Серая копия 32 × 32 (байты) из байтов файла или пути; не открылось — None."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        handle = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else open(source, "rb")
    except OSError:
        return None
    try:
        with handle, Image.open(handle) as im:
            if (im.format or "").lower() == "jpeg":
                im.draft("L", (THUMB_SIDE * 4, THUMB_SIDE * 4))
            small = im.convert("L").resize((THUMB_SIDE, THUMB_SIDE), Image.Resampling.BOX)
            return small.tobytes()
    except Exception:  # noqa: BLE001 — битый или чужой формат: не сравниваем
        return None


def compare(left: bytes, right: bytes) -> tuple[float, float]:
    """(средняя разница, худший квадрат 8 × 8) двух серых копий ``THUMB_SIDE`` × ``THUMB_SIDE``."""
    side = THUMB_SIDE
    block = 8
    per_row = side // block
    sums = [0] * (per_row * per_row)
    total = 0
    for y in range(side):
        base = y * side
        row_block = (y // block) * per_row
        for x in range(side):
            diff = abs(left[base + x] - right[base + x])
            total += diff
            sums[row_block + x // block] += diff
    return total / float(side * side), max(sums) / float(block * block)


def find(db: Any, *, body: bytes, domain: str, phash: Optional[str], width: Optional[int],
         height: Optional[int], data_dir: str) -> Optional[Match]:
    """Похожее фото того же сайта, подтверждённое по пикселям, или None.

    Решение «дубль или крупнее» — у вызывающего (``Match.new_not_larger``)."""
    if not phash or not width or not height or not informative(phash):
        return None
    rows = [r for r in candidates(db, domain=domain, phash=phash)
            if same_aspect(width, height, r["width"], r["height"])]
    if not rows:
        return None
    rows.sort(key=lambda r: (distance(phash, r["phash"]) or 0, -(int(r["width"] or 0) * int(r["height"] or 0))))
    mine: Optional[bytes] = None
    for row in rows[:COMPARE_LIMIT]:
        path = os.path.join(data_dir, str(row["path"]))
        if not os.path.isfile(path):
            continue
        if mine is None:
            mine = thumb(body)
            if mine is None:
                return None
        theirs = thumb(path)
        if theirs is None:
            continue
        mean_diff, block_diff = compare(mine, theirs)
        if mean_diff <= MAX_MEAN_DIFF and block_diff <= MAX_BLOCK_DIFF:
            return Match(row=row, distance=int(distance(phash, row["phash"]) or 0), mean_diff=mean_diff,
                         block_diff=block_diff, new_area=int(width) * int(height),
                         old_area=int(row["width"] or 0) * int(row["height"] or 0))
    return None
