"""Флаг «просили остановиться» для долгих циклов внутри процесса (прокрутка, ожидание капчи, докачка)."""
import threading
_EV = threading.Event()
def request() -> None: _EV.set()
def requested() -> bool: return _EV.is_set()
def reset() -> None: _EV.clear()
def wait(seconds: float) -> bool: return _EV.wait(seconds)
