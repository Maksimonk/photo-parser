"""Категория сайта локальной моделью (D-099): эмбеддинги текста Qwen3-Embedding-0.6B (Apache-2.0).

Исключение из правила «никаких LLM в конвейере» — по прямой просьбе владельца («можно поручить
локальной мини-нейросети»), только для категории сайта; ручная метка и метка ссылки модель не
перезаписывает (``site_categories.set_site``).

* **Вход** — домен, до 8 заголовков его страниц (``site_titles``; для старых данных — заголовки
  страниц собранных фото) и несколько путей страниц. Сеть не нужна: всё уже в базе сбора.
* **Как решает** — не генерация, а сравнение смысла: текст сайта → вектор; оценка категории =
  сходство с её описанием (таблица владельца + слова-примеры ``Category.hints``) + с весом
  ``KNN_WEIGHT`` сходство с ``KNN`` ближайшими сайтами, которые разметил человек (вручную или меткой
  ссылки): чем больше вы разметили сами, тем ближе модель к вашим решениям. Правила по адресу
  (``site_categories.suggest``) идут раньше модели и решают очевидное (gov, вузы, соцсети, видео…).
  Замер (DECISIONS D-099) на 17 сайтах, которые правила не узнают: 11 верно (только описания без
  примеров — 9). Генеративная Qwen3-0.6B окон согласия для этого не годится: на всех 52 сайтах —
  21 верно по названиям категорий, 11–12 буквами.
* **Уверенность** — доля лучшей категории (softmax по оценкам); ниже ``DOUBT_BELOW`` вкладка
  показывает «сомнительно». Каждый сайт считается отдельно — контекст между сайтами не копится.
* **Память.** Модель работает в отдельных процессах; процесс живёт ``RECYCLE_EVERY`` текстов (или
  пока не вырос на ``RSS_GROWTH_MB`` после разогрева) и выходит — память возвращается в ОС целиком,
  следующий процесс загружает модель заново (~2 с). Параллельно — ``workers`` процессов, у каждого
  своя копия модели (~2,4 ГБ) и своя доля ядер. Пишет в базу только главный процесс.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import numpy as np

from . import site_categories as sc

MODEL_NAME = "Qwen3-Embedding-0.6B"
RECYCLE_EVERY = 300  # текстов на один процесс модели, потом новый процесс (память — обратно в ОС)
RSS_GROWTH_MB = 1500  # процесс вырос на столько после разогрева — выходит раньше (остаток — следующему)
RSS_CHECK_EVERY = 32
BATCH = 8
KNN = 5
KNN_WEIGHT = 0.5  # вклад соседей рядом с описанием категории
TEMPERATURE = 0.02  # оценки — косинусы (разница в сотых): softmax с этой «температурой» → уверенность
DEFAULT_LIMIT = 5000
MAX_TOKENS = 512

QUERY = ("Instruct: Определи тип веб-сайта (госсайт, вуз, СМИ, соцсеть, видео, фотосток, магазин, "
         "кино/спорт, энциклопедия/мероприятие, иное) по адресу и заголовкам страниц\nQuery:")


@dataclass
class Item:
    domain: str
    titles: list[str]
    paths: list[str]


@dataclass
class Verdict:
    domain: str
    category: int
    confidence: float
    top: list[tuple[int, float]]


def site_text(item: Item) -> str:
    text = f"Сайт {item.domain}. " + " | ".join(item.titles[:6])
    if item.paths:
        text += " | адреса: " + ", ".join(item.paths[:4])
    return QUERY + text


def category_texts() -> list[str]:
    return [f"{c.name}. {c.description} Примеры: {c.hints}" for c in sc.CATEGORIES]


def model_dir() -> str:
    from .analysis.config import models_dir
    from .analysis.models import SITE_EMBED_DIR

    return os.path.join(models_dir(), SITE_EMBED_DIR)


def runtime_problem() -> Optional[str]:
    """None — модель можно загрузить; иначе причина (без импорта torch)."""
    if _override is not None:
        return None
    import importlib.util

    for module in ("torch", "transformers", "tokenizers", "safetensors"):
        if importlib.util.find_spec(module) is None:
            return f"нет библиотеки {module} (профиль fast; balanced/max: python -m scraper upgrade)"
    from .analysis import models

    missing = [n for n in models.SITE_EMBED_NAMES if not models.is_available(n)]
    if missing:
        return f"нет весов {', '.join(missing)} (python -m scraper models download site_embed …)"
    return None


class QwenEmbedder:
    """Тексты → нормированные векторы (последний токен, как у Qwen3-Embedding)."""

    def __init__(self, directory: str, threads: Optional[int] = None) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        if threads:
            torch.set_num_threads(max(1, int(threads)))
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, padding_side="left")
        self.model = AutoModel.from_pretrained(directory, local_files_only=True, dtype=torch.float32,
                                               trust_remote_code=False).eval()

    def __call__(self, texts: list[str]) -> np.ndarray:
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        with self.torch.inference_mode():
            last = self.model(**batch).last_hidden_state[:, -1]
        return self.torch.nn.functional.normalize(last.float(), dim=-1).numpy()


Embedder = Callable[[list[str]], np.ndarray]
_override: Optional[Callable[[], Embedder]] = None  # тесты: фабрика эмбеддера (работает в этом процессе)


def _rss_mb() -> float:
    """Память процесса сейчас, МБ (Linux — /proc, иначе ``ps``); не узнать — 0."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError, IndexError):
        pass
    import subprocess

    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True,
                             timeout=5).stdout
        return int(out.strip() or 0) / 1e3
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def _worker(texts: list[str], directory: str, threads: int, growth_mb: float) -> tuple[np.ndarray, str]:
    """Один процесс: загрузить модель, посчитать векторы пачки (или её начала), выйти."""
    embed = QwenEmbedder(directory, threads)
    out: list[np.ndarray] = []
    base = 0.0
    done = 0
    for start in range(0, len(texts), BATCH):
        out.append(embed(texts[start:start + BATCH]))
        done += len(texts[start:start + BATCH])
        if done >= RSS_CHECK_EVERY and not base:
            base = _rss_mb()  # после разогрева: первые прогоны torch и так занимают память
        elif base and done % RSS_CHECK_EVERY < BATCH and done < len(texts):
            now = _rss_mb()
            if now - base > growth_mb:
                return np.vstack(out), f"память выросла {base:.0f} → {now:.0f} МБ"
    return (np.vstack(out) if out else np.zeros((0, 0), np.float32)), "пачка"


def embed_texts(texts: list[str], *, workers: int = 1, recycle_every: int = RECYCLE_EVERY,
                growth_mb: float = RSS_GROWTH_MB, log: Callable[[str], None] = print,
                should_stop: Callable[[], bool] = lambda: False) -> Optional[np.ndarray]:
    """Векторы текстов (по порядку). Остановили — None."""
    if not texts:
        return np.zeros((0, 0), np.float32)
    if _override is not None:  # тесты: в этом процессе
        return _override()(texts)
    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    workers = max(1, int(workers))
    threads = max(1, (os.cpu_count() or 2) // workers)
    size = max(BATCH, int(recycle_every))
    queue = [(i, texts[i:i + size]) for i in range(0, len(texts), size)]
    parts: dict[int, np.ndarray] = {}
    done_n, started = 0, time.monotonic()
    # max_tasks_per_child=1: процесс берёт одну пачку и выходит — память модели возвращается в ОС
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
        running: dict[Any, tuple[int, list[str]]] = {}
        while queue or running:
            while queue and len(running) < workers and not should_stop():
                start, chunk = queue.pop(0)
                running[pool.submit(_worker, chunk, model_dir(), threads, growth_mb)] = (start, chunk)
            if not running:
                break
            finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in finished:
                start, chunk = running.pop(fut)
                vectors, why = fut.result()
                parts[start] = vectors
                done_n += len(vectors)
                if len(vectors) < len(chunk):  # вышел раньше по памяти — остаток следующему процессу
                    queue.insert(0, (start + len(vectors), chunk[len(vectors):]))
                    log(f"[*] модель категорий: процесс перезапущен ({why})")
            log(f"[*] категории: посчитано текстов {done_n} из {len(texts)} "
                f"({done_n / max(0.1, time.monotonic() - started):.1f}/с)")
            if should_stop():
                return None
    return np.vstack([parts[k] for k in sorted(parts)])


def score(site_vecs: np.ndarray, cat_vecs: np.ndarray, seed_vecs: np.ndarray, seed_labels: list[int],
          domains: list[str], seed_domains: list[str]) -> list[Verdict]:
    """Оценка = сходство с описанием категории + среднее сходство с ``KNN`` ближайшими размеченными."""
    zero = site_vecs @ cat_vecs.T
    out = []
    labels = np.asarray(seed_labels, dtype=int)
    sim = site_vecs @ seed_vecs.T if len(seed_labels) else np.zeros((len(domains), 0))
    for i, domain in enumerate(domains):
        total = zero[i].copy()
        if sim.shape[1]:
            row = sim[i].copy()
            row[[j for j, d in enumerate(seed_domains) if d == domain]] = -np.inf  # сам себе не сосед
            idx = [j for j in np.argsort(-row)[:KNN] if np.isfinite(row[j])]
            knn = np.zeros(len(total))
            for j in idx:
                knn[labels[j] - 1] += row[j]
            total += KNN_WEIGHT * knn / KNN
        p = np.exp((total - total.max()) / TEMPERATURE)
        p /= p.sum()
        order = np.argsort(-p)
        out.append(Verdict(domain, int(order[0]) + 1, round(float(p[order[0]]), 3),
                           [(int(k) + 1, round(float(p[k]), 3)) for k in order[:3]]))
    return out


def classify(db: Any, items: list[Item], *, workers: int = 1, log: Callable[[str], None] = print,
             should_stop: Callable[[], bool] = lambda: False) -> Optional[list[Verdict]]:
    """Разметить сайты: соседи — сайты, размеченные человеком (вручную / меткой ссылки).

    Правила по адресу в соседи не идут: их сайты почти все госсайты и вузы — соседи тянули к ним."""
    if not items:
        return []
    seeds = [r for r in db.query_all("SELECT domain, category FROM site_categories WHERE source IN ('manual', 'link')")]
    seed_items = [Item(r["domain"], sc.titles_for(db, r["domain"]), sc.sample_paths(db, r["domain"])) for r in seeds]
    texts = category_texts() + [site_text(i) for i in seed_items] + [site_text(i) for i in items]
    vecs = embed_texts(texts, workers=workers, log=log, should_stop=should_stop)
    if vecs is None:
        return None
    n_cat, n_seed = len(sc.CATEGORIES), len(seed_items)
    return score(vecs[n_cat + n_seed:], vecs[:n_cat], vecs[n_cat:n_cat + n_seed],
                 [int(r["category"]) for r in seeds], [i.domain for i in items], [r["domain"] for r in seeds])


def pending_items(db: Any, *, redo: bool = False, limit: int = DEFAULT_LIMIT,
                  domains: Optional[Iterable[str]] = None) -> list[Item]:
    """Сайты для модели: без категории (``redo`` — и размеченные моделью)."""
    have = {r["domain"]: r["source"] for r in db.query_all("SELECT domain, source FROM site_categories")}
    weight = {r["domain"]: (int(r["images"] or 0), int(r["pages"] or 0)) for r in db.query_all(
        "SELECT l.domain, COUNT(*) AS pages, (SELECT COUNT(*) FROM images i WHERE i.domain = l.domain) AS images "
        "FROM links l WHERE l.domain IS NOT NULL AND l.domain != '' GROUP BY l.domain")}
    pool = list(domains) if domains is not None else sc.known_domains(db)
    todo = [d for d in pool if d not in have or (redo and have[d] == "model")]
    todo.sort(key=lambda d: (-weight.get(d, (0, 0))[0], -weight.get(d, (0, 0))[1], d))
    return [Item(d, sc.titles_for(db, d), sc.sample_paths(db, d)) for d in todo[:max(0, int(limit))]]


def store(db: Any, v: Verdict) -> bool:
    alt = ", ".join(f"{c}:{p:.0%}" for c, p in v.top)
    return sc.set_site(db, v.domain, v.category, "model", confidence=v.confidence, reason=f"модель: {alt}",
                       model=MODEL_NAME)
