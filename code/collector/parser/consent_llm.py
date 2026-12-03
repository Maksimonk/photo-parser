"""Маленькая LLM для окон согласия: выбрать кнопку «согласен», когда правила не узнали надпись.

Исключение из правила проекта «никаких LLM в конвейере» — по прямой просьбе владельца и только
для окон согласия (D-073). Модель — Qwen3-0.6B (Apache-2.0), локально на CPU через
``transformers`` + ``torch`` (профили balanced / max); веса — в каталоге моделей проекта
(``python -m scraper models download``), сеть при работе не нужна. Нет ``transformers``/``torch``
или весов (профиль fast) — работает только слой правил, в журнале одна строка.

Что решает код, а не модель (``consent.py``): окно должно быть перекрывающим и про
cookie/данные; в окне нет полей пароля/e-mail/телефона/карты; текст не похож на возрастной
барьер, вход/регистрацию, подписку/оплату; модели показываются только разрешённые кнопки этого
окна (не отказ, не настройки/подробнее, не вход/покупка/подписка/удаление, не ссылки на другие
страницы). Модель отвечает надписью одной из них или ``none``; ответ сверяется с
разрешённым списком дословно. Решение кэшируется в памяти процесса по домену и отпечатку окна —
модель зовётся один раз на окно домена (и не больше ``MAX_CALLS_PER_HOST`` раз на домен).
"""

from __future__ import annotations

import importlib.util
import os
import threading
import time
from typing import Any, Callable, Optional

from .activity import log as activity_log
from . import consent

# chooser(text, labels) -> индекс выбранной надписи или None
Chooser = Callable[[str, list[str]], Optional[int]]

MAX_CALLS_PER_HOST = 3
MAX_TEXT_TOKENS = 300  # текст окна в подсказке (с примерами вся подсказка ~550 токенов)
MAX_NEW_TOKENS = 16    # надпись кнопки или «none»; обычно генерация стоп раньше (см. _Prefix)
# fp32: на CPU Apple bf16 в 4–5 раз медленнее (замер D-073), памяти ~2,6 ГБ против ~1,2 ГБ
torch_dtype = "float32"

SYSTEM_PROMPT = (
    "You help a web crawler close cookie consent pop-ups. Copy exactly the text of the one button that "
    "accepts, agrees, allows or says OK / continue. Buttons that only open a policy, details, partners or "
    "settings do not accept. If no button accepts, reply none."
)
# Примеры в подсказке (на 16 окнах 0,6B с ними выбирает верно 14, без них — 6; см. D-073)
FEW_SHOT = (
    ("We use cookies to improve your experience.", ("Customize", "Sounds good"), "Sounds good"),
    ("Diese Website verwendet Cookies.", ("Datenschutz", "Impressum"), "none"),
    ("Мы используем cookie.", ("Подробнее", "Ладно, понятно"), "Ладно, понятно"),
    ("Utilizamos cookies.", ("Vale", "Más información"), "Vale"),
    ("我们使用Cookie。", ("隐私政策",), "none"),
)

# простаивающая модель (~3,4 ГБ в fp32) выгружается: окна согласия бывают в начале визита сайта
IDLE_UNLOAD_SECONDS = 300
# и после стольких вызовов подряд (D-099): контекст между окнами не хранится, но память процесса от
# прогонов torch фрагментируется — выгрузка с возвратом памяти в ОС, при следующем окне модель
# загрузится заново (~3 с)
RELOAD_AFTER_CALLS = 40

_lock = threading.Lock()
_state: dict[str, Any] = {"chooser": None, "problem": None, "logged": False, "settings": None,
                          "used": 0.0, "calls": 0}
_decisions: dict[tuple[str, str], Optional[str]] = {}
_calls: dict[str, int] = {}
_override: Optional[Chooser] = None


def model_dir() -> str:
    from .analysis.config import models_dir
    from .analysis.models import CONSENT_LLM_DIR

    return os.path.join(models_dir(), CONSENT_LLM_DIR)


def enabled() -> bool:
    """Настройка ``consent_llm``: env PHOTO_PARSER_CONSENT_LLM, иначе settings.json (None = да)."""
    flag = consent.env_flag("PHOTO_PARSER_CONSENT_LLM")
    if flag is not None:
        return flag
    from .settings import load_settings, settings_path

    path = settings_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None
    cached = _state.get("settings")
    if cached and cached[0] == (path, mtime):
        return cached[1]
    try:
        value = load_settings(path).consent_llm is not False
    except (OSError, ValueError):
        value = True
    _state["settings"] = ((path, mtime), value)
    return value


def runtime_problem() -> Optional[str]:
    """None — модель можно загрузить; иначе причина (без импорта torch)."""
    if _override is not None:
        return None
    for module in ("torch", "transformers", "tokenizers", "safetensors"):
        if importlib.util.find_spec(module) is None:
            return f"нет библиотеки {module} (профиль fast; balanced/max: python main.py --upgrade)"
    from .analysis import models

    missing = [n for n in models.CONSENT_LLM_NAMES
               if n != "consent_llm_license" and not models.is_available(n)]
    if missing:
        return f"нет весов {', '.join(missing)} (python -m scraper models download consent_llm …)"
    return None


def set_chooser(chooser: Optional[Chooser]) -> None:
    """Подменить модель (тесты) и сбросить кэш решений."""
    global _override
    with _lock:
        _override = chooser
        _state["chooser"] = None
        _state["problem"] = None
        _state["logged"] = False
    reset_memory()


def reset_memory() -> None:
    with _lock:
        _decisions.clear()
        _calls.clear()


# кириллица, похожая на латиницу: модель пишет «Ok» вместо «Ок»
_FOLD = str.maketrans("аеорсухкмтвнліїё", "aeopcyxkmtbhiiie")


def _fold(text: str) -> str:
    return consent.normalize_label(text).translate(_FOLD)


def _clean_answer(answer: str) -> str:
    text = (answer or "").strip()
    text = text.splitlines()[0] if text else ""
    return text.strip().lstrip("-*•").strip().strip("\"'«»“”`")


def compatible(answer: str, labels: list[str]) -> list[int]:
    """Индексы надписей, с которыми ответ ещё совместим (один — префикс другого); -1 — «none»."""
    got = _fold(_clean_answer(answer))
    if not got:
        return list(range(len(labels))) + [-1]
    out = []
    for i, label in enumerate([*labels, "none"]):
        want = _fold(label)
        if want.startswith(got) or got.startswith(want):
            out.append(i if i < len(labels) else -1)
    return out


def parse_answer(answer: str, labels: list[str]) -> Optional[int]:
    """Ответ модели → индекс надписи; None — «none» или ответ не из списка.

    Дословное совпадение (без регистра, с заменой кириллицы-двойника латиницей), иначе
    единственная надпись, совместимая с ответом (генерацию обрываем, как только она однозначна).
    """
    text = _clean_answer(answer)
    norm = _fold(text)
    if not norm or norm in ("none", "heт", "нет", "no"):
        return None
    for i, label in enumerate(labels):
        if _fold(label) == norm:
            return i
    if norm.isdigit() and 1 <= int(norm) <= len(labels):
        return int(norm) - 1
    left = compatible(text, labels)
    if len(left) == 1 and left[0] >= 0 and len(norm) >= 2:
        return left[0]
    return None


def build_messages(text: str, labels: list[str]) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_text, shot_labels, answer in FEW_SHOT:
        listing = "\n".join(f"- {x}" for x in shot_labels)
        msgs.append({"role": "user", "content": f"Pop-up: {shot_text}\nButtons:\n{listing}"})
        msgs.append({"role": "assistant", "content": answer})
    listing = "\n".join(f"- {x}" for x in labels)
    msgs.append({"role": "user", "content": f"Pop-up: {text}\nButtons:\n{listing}"})
    return msgs


class QwenChooser:
    """Qwen3-0.6B на CPU: greedy, до 16 новых токенов (стоп, как только ответ однозначен), без «размышлений»."""

    def __init__(self, directory: str) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=getattr(torch, torch_dtype), trust_remote_code=False,
        )
        self.model.eval()
        eos = self.tokenizer.eos_token_id
        self.generation = GenerationConfig(
            max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=eos, eos_token_id=eos,
        )

    def _trim(self, text: str) -> str:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= MAX_TEXT_TOKENS:
            return text
        return self.tokenizer.decode(ids[:MAX_TEXT_TOKENS]) + " …"

    def answer(self, text: str, labels: list[str]) -> str:
        msgs = build_messages(self._trim(text), labels)
        inputs = self.tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True,
        )
        start = inputs["input_ids"].shape[1]
        tokenizer = self.tokenizer

        def decided(input_ids, scores, **kwargs) -> bool:
            # ответ уже однозначен (одна совместимая надпись или ни одной) — дальше не генерируем
            text = tokenizer.decode(input_ids[0, start:], skip_special_tokens=True)
            if not _clean_answer(text):
                return False
            left = compatible(text, labels)
            if len(left) != 1:
                return not left
            target = "none" if left[0] < 0 else labels[left[0]]
            return len(_fold(_clean_answer(text))) >= min(len(_fold(target)), 2)

        from transformers import StoppingCriteria, StoppingCriteriaList

        class _Decided(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return decided(input_ids, scores)

        with self.torch.inference_mode():
            out = self.model.generate(**inputs, generation_config=self.generation,
                                      stopping_criteria=StoppingCriteriaList([_Decided()]))
        return self.tokenizer.decode(out[0, start:], skip_special_tokens=True)

    def __call__(self, text: str, labels: list[str]) -> Optional[int]:
        return parse_answer(self.answer(text, labels), labels)


def get_chooser() -> Optional[Chooser]:
    """Модель (лениво, один раз на процесс) или None, если её нет."""
    if _override is not None:
        return _override
    with _lock:
        if _state["chooser"] is not None:
            return _state["chooser"]
        if _state["problem"]:
            return None
        problem = runtime_problem()
        if problem is None:
            started = time.monotonic()
            try:
                _state["chooser"] = QwenChooser(model_dir())
            except Exception as exc:  # noqa: BLE001 — битые веса / несовместимая версия
                problem = f"модель не загрузилась: {type(exc).__name__}: {exc}"[:300]
            else:
                took = time.monotonic() - started
                print(f"[*] Согласие: загрузил маленькую LLM (Qwen3-0.6B) за {took:.1f} с")
                activity_log("consent_llm_load", model_dir(), f"seconds={took:.1f}", level="ok")
                return _state["chooser"]
        _state["problem"] = problem
        if not _state["logged"]:
            _state["logged"] = True
            print(f"[*] Согласие: LLM недоступна — только правила ({problem})")
            activity_log("consent_llm_unavailable", "", str(problem), level="info")
        return None


def release_if_idle(now: Optional[float] = None) -> bool:
    """Выгрузить модель, если ею не пользовались ``IDLE_UNLOAD_SECONDS``. True — выгрузили."""
    if _state["chooser"] is None:
        return False
    now = time.monotonic() if now is None else now
    with _lock:
        if _state["chooser"] is None or now - _state["used"] < IDLE_UNLOAD_SECONDS:
            return False
        _state["chooser"] = None
    _return_memory()
    activity_log("consent_llm_unload", "", f"idle>{IDLE_UNLOAD_SECONDS}s", level="info")
    return True


def _after_call() -> None:
    """Счёт вызовов: после ``RELOAD_AFTER_CALLS`` модель выгружается (следующее окно загрузит заново)."""
    with _lock:
        _state["calls"] = int(_state.get("calls") or 0) + 1
        if _override is not None or _state["chooser"] is None or _state["calls"] < RELOAD_AFTER_CALLS:
            return
        _state["chooser"] = None
        _state["calls"] = 0
    _return_memory()
    activity_log("consent_llm_unload", "", f"calls>={RELOAD_AFTER_CALLS}", level="info")


def _return_memory() -> None:
    """Сборка мусора и (Linux, glibc) возврат свободной памяти кучи в ОС."""
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # не Linux / не glibc


def _short(text: str, limit: int = 140) -> str:
    return " ".join((text or "").split())[:limit]


def try_overlay(page, *, host: str, url: str) -> Optional[str]:
    """Окно про cookie/данные, которое правила не нажали: выбрать кнопку моделью и нажать.

    Возвращает надпись нажатой кнопки или None.
    """
    if not enabled():
        return None
    if _override is None:
        with _lock:
            known_problem = _state["problem"]
        if known_problem:
            return None
        if _state["chooser"] is None:
            problem = runtime_problem()
            if problem:
                get_chooser()  # одна строка в журнале о том, что модели нет
                return None
    found = consent.find_overlay(page)
    if not found:
        return None
    frame, overlay = found
    fingerprint = consent.overlay_fingerprint(overlay)
    key = (host, fingerprint)
    where = f"fp={fingerprint} box={overlay.get('tag')}#{overlay.get('id')}.{_short(overlay.get('cls') or '', 40)} " \
            f"share={overlay.get('share')} frame={int(bool(overlay.get('frame')))}"
    with _lock:
        cached = key in _decisions
        choice = _decisions.get(key)
        calls = _calls.get(host, 0)
    if not cached:
        reason = consent.overlay_block_reason(overlay)
        allowed = consent.allowed_llm_buttons(overlay)
        if reason is None and not allowed:
            reason = "no_allowed_buttons"
        if reason is not None:
            with _lock:
                _decisions[key] = None
            labels = [b.get("label") for b in overlay.get("buttons") or []]
            print(f"[*] Согласие: окно не для модели ({reason}) — не нажимаю")
            activity_log("consent_llm_skip", url, f"reason={reason} {where} buttons={labels} "
                         f"text={_short(overlay.get('text') or '')}", level="info")
            return None
        if calls >= MAX_CALLS_PER_HOST:
            return None
        chooser = get_chooser()
        if chooser is None:
            return None
        labels = [str(b["label"]) for b in allowed]
        started = time.monotonic()
        try:
            with _lock:
                index = chooser(overlay.get("text") or "", labels)
        except Exception as exc:  # noqa: BLE001 — модель не должна ронять сбор
            index = None
            activity_log("consent_llm_error", url, f"{type(exc).__name__}: {exc}"[:300], level="warn")
        took = time.monotonic() - started
        _state["used"] = time.monotonic()
        _after_call()
        choice = labels[index] if index is not None and 0 <= index < len(labels) else None
        with _lock:
            _decisions[key] = choice
            _calls[host] = calls + 1
        activity_log("consent_llm_choice", url,
                     f"choice={choice!r} seconds={took:.2f} offered={labels} {where} "
                     f"text={_short(overlay.get('text') or '')}", level="info")
        print(f"[*] Согласие: модель выбрала {('«' + choice + '»') if choice else 'ничего'} "
              f"из {labels} за {took:.1f} с")
    if not choice:
        return None
    # жмём только разрешённую кнопку этого окна с той же надписью (проверка — ещё раз, кодом)
    allowed = consent.allowed_llm_buttons(overlay)
    button = next((b for b in allowed if b.get("label") == choice), None)
    if button is None or consent.overlay_block_reason(overlay) is not None:
        return None
    gone = consent._click_marked(page, frame, f'[data-parser-cbtn="{int(button["i"])}"]')
    print(f"[*] Согласие: нажал «{choice}» (выбор модели)")
    activity_log("consent_llm_click", url, f"label={choice} gone={int(gone)} {where}", level="ok")
    return choice
