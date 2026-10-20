"""Поиск ближайших соседей: numpy для малых объёмов, FAISS — в своём процессе.

На macOS FAISS и torch везут каждый свою копию OpenMP (libomp); та, что
инициализируется второй, роняет процесс (OMP Error #15, abort) — в любом
порядке. Обход ``KMP_DUPLICATE_LIB_OK`` сама Intel называет небезопасным (тихо
неверные результаты) — для поиска дублей недопустимо. Поэтому FAISS работает
только в дочернем процессе без torch (векторы — через временные .npy);
не вышло — запасной путь на numpy.

Запуск дочернего процесса: ``python -m parser.analysis.knn base.npy query.npy k out.npz``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np

EXACT_SEARCH_LIMIT = 50_000


def _faiss_search(base: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    dim = base.shape[1]
    if len(base) <= EXACT_SEARCH_LIMIT:
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = 96
    index.add(np.ascontiguousarray(base, dtype=np.float32))
    return index.search(np.ascontiguousarray(queries, dtype=np.float32), k)


def numpy_search(base: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    sims_out, idx_out = [], []
    for start in range(0, len(queries), 256):
        sims = queries[start:start + 256] @ base.T
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-part, axis=1)
        idx_out.append(np.take_along_axis(top, order, axis=1))
        sims_out.append(np.take_along_axis(part, order, axis=1))
    return np.vstack(sims_out), np.vstack(idx_out)


NUMPY_LIMIT = 5_000  # до стольких векторов — numpy в процессе: быстро и без OpenMP
LAST_BACKEND = ""  # numpy | faiss-child | numpy-fallback — для журнала и тестов


def search(base: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k ближайших по скалярному произведению (векторы L2-нормированы).

    FAISS в основной процесс не загружается никогда: на macOS его libomp и libomp
    torch не уживаются в любом порядке загрузки (кто второй — тот роняет процесс).
    """
    import importlib.util

    global LAST_BACKEND
    k = max(1, min(int(k), len(base)))
    if len(base) <= NUMPY_LIMIT or importlib.util.find_spec("faiss") is None:
        LAST_BACKEND = "numpy"
        return numpy_search(base, queries, k)
    try:
        result = _search_in_child(base, queries, k)
        LAST_BACKEND = "faiss-child"
        return result
    except Exception:  # noqa: BLE001 — дочерний процесс не смог: медленнее, но верно
        LAST_BACKEND = "numpy-fallback"
        return numpy_search(base, queries, k)


def _search_in_child(base: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="photo-parser-knn-") as tmp:
        base_path = os.path.join(tmp, "base.npy")
        np.save(base_path, np.ascontiguousarray(base, dtype=np.float32))
        return search_file_in_child(base_path, queries, k)


def search_file_in_child(base_path: str, queries: np.ndarray, k: int,
                         timeout: float = 6 * 3600) -> tuple[np.ndarray, np.ndarray]:
    """FAISS в дочернем процессе по уже записанному ``base.npy`` (без лишней копии базы)."""
    package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with tempfile.TemporaryDirectory(prefix="photo-parser-knn-") as tmp:
        query_path, out_path = os.path.join(tmp, "query.npy"), os.path.join(tmp, "out.npz")
        np.save(query_path, np.ascontiguousarray(queries, dtype=np.float32))
        env = dict(os.environ, PYTHONPATH=package_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        subprocess.run([sys.executable, "-m", "parser.analysis.knn", base_path, query_path, str(k), out_path],
                       env=env, check=True, capture_output=True, timeout=timeout)
        data = np.load(out_path)
        return data["sims"], data["idx"]


def streaming_search(base: np.ndarray, queries: np.ndarray, k: int, *, query_block: int = 64,
                     base_block: int = 65_536) -> tuple[np.ndarray, np.ndarray]:
    """Точный k-NN без матрицы «все запросы × вся база»: база (можно ``np.memmap``)
    читается блоками, на каждый блок запросов держится текущий топ-k.

    Память — ``query_block × base_block`` float32 (64 × 65 536 ≈ 16 МБ), а не N²;
    время — O(запросов × базы), поэтому для «всё со всеми» на сотнях тысяч лиц лучше
    FAISS (``search_file_in_child``).
    """
    n = len(base)
    k = max(1, min(int(k), n))
    out_sims = np.full((len(queries), k), -np.inf, dtype=np.float32)
    out_idx = np.full((len(queries), k), -1, dtype=np.int64)
    for q0 in range(0, len(queries), query_block):
        q = np.ascontiguousarray(queries[q0:q0 + query_block], dtype=np.float32)
        best_s = np.full((len(q), k), -np.inf, dtype=np.float32)
        best_i = np.full((len(q), k), -1, dtype=np.int64)
        for b0 in range(0, n, base_block):
            block = np.asarray(base[b0:b0 + base_block], dtype=np.float32)
            sims = q @ block.T
            kk = min(k, sims.shape[1])
            top = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            cand_s = np.concatenate([best_s, np.take_along_axis(sims, top, axis=1)], axis=1)
            cand_i = np.concatenate([best_i, top + b0], axis=1)
            keep = np.argpartition(-cand_s, k - 1, axis=1)[:, :k]
            best_s = np.take_along_axis(cand_s, keep, axis=1)
            best_i = np.take_along_axis(cand_i, keep, axis=1)
        order = np.argsort(-best_s, axis=1, kind="stable")
        out_sims[q0:q0 + len(q)] = np.take_along_axis(best_s, order, axis=1)
        out_idx[q0:q0 + len(q)] = np.take_along_axis(best_i, order, axis=1)
    return out_sims, out_idx


def main(argv: list[str]) -> int:
    base_path, query_path, k, out_path = argv
    sims, idx = _faiss_search(np.load(base_path), np.load(query_path), int(k))
    np.savez(out_path, sims=sims, idx=idx)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
