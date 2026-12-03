"""``python -m bgremove serve | download | cut <снимок> <выход.png>`` (D-093)."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bgremove", description="Отделение человека от фона: белый фон, чёткая граница")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="HTTP-сервис (настройки — переменные BGREMOVE_*)")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    d = sub.add_parser("download", help="скачать веса и проверить sha256")
    d.add_argument("--dir")
    c = sub.add_parser("cut", help="один снимок → PNG на белом фоне (без сервиса)")
    c.add_argument("src")
    c.add_argument("dst")
    c.add_argument("--dir")
    c.add_argument("--mask", help="ещё сохранить маску сюда")
    c.add_argument("--color", default="#FFFFFF")
    args = ap.parse_args(argv)

    if args.cmd == "download":
        from . import models

        models.download(directory=args.dir)
        return 0
    if args.cmd == "serve":
        from .server import Config, serve

        cfg = Config()
        if args.host:
            cfg.host = args.host
        if args.port:
            cfg.port = args.port
        serve(cfg, log=lambda m: print(m, flush=True))
        return 0
    from . import protocol
    from .engine import Engine

    with open(args.src, "rb") as fh:
        bgr = protocol.decode_image(fh.read())
    res = Engine.load(args.dir, download=False).remove(bgr, color=protocol.parse_color(args.color))
    with open(args.dst, "wb") as fh:
        fh.write(protocol.png(res.image))
    if args.mask:
        with open(args.mask, "wb") as fh:
            fh.write(protocol.mask_png(res.mask))
    print(res.metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
