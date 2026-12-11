"""A bounded buffer on top of either monitor.

The monitor's state holds the items; `capacity` is fixed when the state is
created with initial_state(). Two condition variables: producers wait for
"not_full", consumers for "not_empty".
"""
from __future__ import annotations

from typing import Any

from monitor import Monitor


def initial_state(capacity: int) -> dict[str, Any]:
    return {"items": [], "capacity": capacity}


def put(m: Monitor, item: Any) -> None:
    with m:
        while len(m.state["items"]) >= m.state["capacity"]:
            m.wait("not_full")
        m.state["items"].append(item)
        m.signal("not_empty")


def get(m: Monitor) -> Any:
    with m:
        while not m.state["items"]:
            m.wait("not_empty")
        item = m.state["items"].pop(0)
        m.signal("not_full")
        return item
