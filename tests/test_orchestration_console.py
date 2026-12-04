"""console.log из нескольких процессов (обрезка без FileNotFoundError) и метка строк вкладки (F16)."""

from __future__ import annotations

import io
import multiprocessing
import os

from parser import console


def _hammer(path: str, n: int, errors) -> None:
    for i in range(n):
        try:
            console.shared_append(path, f"{os.getpid()} строка {i:05d} {'x' * 200}\n".encode(),
                                  max_bytes=20_000, keep_bytes=5_000)
        except Exception as exc:  # noqa: BLE001
            errors.put(repr(exc))


def test_rotation_from_many_processes_does_not_raise(tmp_path):
    path = str(tmp_path / "console.log")
    ctx = multiprocessing.get_context("spawn")
    errors = ctx.Queue()
    procs = [ctx.Process(target=_hammer, args=(path, 300, errors)) for _ in range(6)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(60)
    found = []
    while not errors.empty():
        found.append(errors.get())
    assert not found, found[:3]
    assert os.path.getsize(path) <= 20_000 + 300
    # обрезка не оставляет чужих временных файлов
    assert not [n for n in os.listdir(tmp_path) if ".tmp" in n]


def test_append_swallows_write_errors(dataset, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("гонка обрезки")

    monkeypatch.setattr(console, "shared_append", boom)
    console.append("строка\n")  # не падает


def test_tee_prefixes_every_line_and_survives_dead_terminal(dataset):
    out = io.StringIO()
    tee = console._Tee(out, "[вкл 3] ")
    tee.write("\n[*] первая")
    tee.write(" строка\nвторая\n")
    assert out.getvalue() == "\n[вкл 3] [*] первая строка\n[вкл 3] вторая\n"

    class Dead(io.StringIO):
        def write(self, s):
            raise OSError(5, "EIO")

    assert console._Tee(Dead(), "").write("текст\n") == len("текст\n")
