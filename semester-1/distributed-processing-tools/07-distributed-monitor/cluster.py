"""Run a workload on N processes that share one monitor.

    results, messages = run("token", n, workload, *args, initial_state=...)

`kind` is "central" (plus a coordinator process) or "token". Each process
builds its monitor, waits until all processes have, calls
workload(monitor, me, n, *args), closes the monitor and sends back what the
workload returned and how many messages it caused.
Processes are started with the "spawn" method, so workloads must be
module-level functions (as in workloads.py).
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import socket
import time
from typing import Any, Callable

import central
from token_monitor import TokenMonitor


def free_ports(k: int) -> list[int]:
    socks = [socket.socket() for _ in range(k)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _member(kind: str, me: int, n: int, addresses: list[str], state: dict,
            workload: Callable, args: tuple, start: Any, out: mp.Queue) -> None:
    if kind == "central":
        monitor = central.CentralMonitor(me, addresses[0])
    else:
        monitor = TokenMonitor(me, addresses, state)
    start.wait()            # so that the processes contend from the first entry
    result = workload(monitor, me, n, *args)
    monitor.close()
    out.put((me, result, monitor.messages))


def run(kind: str, n: int, workload: Callable, *args: Any,
        initial_state: dict[str, Any], timeout: float = 60) -> tuple[list[Any], int]:
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    start = ctx.Barrier(n)
    procs = []
    if kind == "central":
        addresses = [f"tcp://127.0.0.1:{free_ports(1)[0]}"]     # the coordinator
        procs.append(ctx.Process(target=central.serve, args=(addresses[0], n, initial_state)))
    elif kind == "token":
        addresses = [f"tcp://127.0.0.1:{p}" for p in free_ports(n)]
    else:
        raise ValueError(f"unknown monitor kind: {kind}")
    for i in range(n):
        procs.append(ctx.Process(target=_member,
                                 args=(kind, i, n, addresses, initial_state, workload, args, start, out)))
    for p in procs:
        p.start()
    deadline = time.monotonic() + timeout
    collected = []
    try:
        while len(collected) < n:
            try:
                collected.append(out.get(timeout=0.2))
            except queue.Empty:
                crashed = [p for p in procs if p.exitcode not in (None, 0)]
                if crashed:
                    raise RuntimeError(f"{crashed[0].name} exited with code {crashed[0].exitcode}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{n - len(collected)} of {n} processes did not finish")
        collected.sort()
    finally:
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
    return [r for _, r, _ in collected], sum(m for _, _, m in collected)
