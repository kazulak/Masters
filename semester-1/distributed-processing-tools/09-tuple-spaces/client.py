"""A client of server.py with the TupleSpace API: out, in_, rd, inp, rdp.

Each client is one DEALER socket and makes one request at a time.
"""
from __future__ import annotations

import json
from typing import Any

import zmq

import wire


class RemoteSpace:
    def __init__(self, endpoint: str = "tcp://localhost:5570") -> None:
        self.sock = zmq.Context.instance().socket(zmq.DEALER)
        self.sock.connect(endpoint)

    def _call(self, op: str, fields: tuple[Any, ...], timeout: float | None = None) -> Any:
        self.sock.send(json.dumps({"op": op, "tuple": wire.encode(tuple(fields))}).encode())
        if timeout is not None and not self.sock.poll(int(timeout * 1000)):
            # The request stays queued at the server; this socket cannot be reused.
            self.sock.close(linger=0)
            raise TimeoutError(f"{op} {fields}: no reply in {timeout} s")
        reply = json.loads(self.sock.recv())
        if "error" in reply:
            raise ValueError(reply["error"])
        return None if reply["tuple"] is None else wire.decode(reply["tuple"])

    def out(self, t: tuple[Any, ...]) -> None:
        self._call("out", t)

    def in_(self, template: tuple[Any, ...], timeout: float | None = None) -> tuple[Any, ...]:
        return self._call("in", template, timeout)

    def rd(self, template: tuple[Any, ...], timeout: float | None = None) -> tuple[Any, ...]:
        return self._call("rd", template, timeout)

    def inp(self, template: tuple[Any, ...]) -> tuple[Any, ...] | None:
        return self._call("inp", template)

    def rdp(self, template: tuple[Any, ...]) -> tuple[Any, ...] | None:
        return self._call("rdp", template)

    def stop_server(self) -> None:
        self._call("stop", ())

    def close(self) -> None:
        self.sock.close(linger=1000)
