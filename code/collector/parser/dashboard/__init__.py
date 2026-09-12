"""Веб-дашборд: живые выборки из SQLite, без снимка на старте."""

from typing import Optional

from ..activity import log as activity_log
from ..errors import report_exc
from .server import (
    APP_NAME,
    DashboardHandle,
    start_dashboard,
    stop_dashboard,
    wait_until_interrupt,
)

__all__ = [
    "APP_NAME",
    "DashboardHandle",
    "launch_dashboard",
    "start_dashboard",
    "stop_dashboard",
    "wait_until_interrupt",
]


def launch_dashboard(
    *,
    db_path: Optional[str] = None,
    port: Optional[int] = None,
) -> Optional[DashboardHandle]:
    """Поднять дашборд и напечатать URL. Ошибка не роняет парсер."""
    try:
        handle = start_dashboard(db_path=db_path or None, port=port)
    except Exception as exc:  # noqa: BLE001
        report_exc("dashboard_start", "127.0.0.1", exc)
        return None
    print(f"[*] Дашборд: {handle.url}  (только просмотр: журнал, терминал, ошибки, SQLite)")
    activity_log("dashboard_start", handle.url, f"port={handle.port}", level="ok")
    return handle
