"""JSON encoding of tuples and templates for server.py and client.py.

Tuples are JSON arrays. A formal field becomes {"?": "int"} (or "float",
"str", "bool", "any"); every other field is sent as its JSON value. A JSON
array comes back as a Python list, so tuple fields should be scalars.
"""
from __future__ import annotations

from typing import Any

from tuplespace import ANY

TYPES: dict[str, type] = {"int": int, "float": float, "str": str, "bool": bool, "any": ANY}
NAMES = {t: name for name, t in TYPES.items()}


def encode(fields: tuple[Any, ...]) -> list[Any]:
    return [{"?": NAMES[f]} if isinstance(f, type) else f for f in fields]


def decode(fields: list[Any]) -> tuple[Any, ...]:
    return tuple(TYPES[f["?"]] if isinstance(f, dict) and "?" in f else f for f in fields)
