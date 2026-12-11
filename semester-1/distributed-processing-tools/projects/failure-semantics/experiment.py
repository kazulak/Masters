"""Which failure semantics does each combination give? Prints a Markdown table.

Each row starts a fresh server and proxy, makes CALLS calls of ADD(1) through
the proxy, and asks the server directly how often each call was executed.

    done      the client got a reply
    failed    the client gave up (after its retries)
    applied   the server's counter
    twice     calls executed more than once
    never     calls never executed

At-most-once means twice = 0; at-least-once means never = 0; both is exactly once.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
CALLS = 300
SEED = 7
UDP_FAULTS = ["--lose-request", "0.1", "--lose-reply", "0.1", "--duplicate", "0.05",
              "--delay", "0.1", "30"]
TCP_FAULTS = ["--lose-request", "0.05", "--lose-reply", "0.05"]

ROWS = [   # transport, server options, client retries
    ("udp", [], 0),
    ("udp", ["--xid-cache"], 0),
    ("udp", ["--dedup"], 0),
    ("tcp", [], 0),
    ("tcp", [], 3),
    ("tcp", ["--dedup"], 3),
]


def free_port() -> int:
    """A port free for both TCP and UDP."""
    while True:
        with socket.socket() as t:
            t.bind(("127.0.0.1", 0))
            port = t.getsockname()[1]
            with socket.socket(type=socket.SOCK_DGRAM) as u:
                try:
                    u.bind(("127.0.0.1", port))
                    return port
                except OSError:
                    continue


def start(cmd: list[str], ready: str) -> subprocess.Popen:
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, text=True)
    line = proc.stdout.readline()
    if not line.startswith(ready):
        proc.kill()
        raise RuntimeError(f"{cmd[0]} did not start: {line!r}")
    return proc


def words(line: str) -> dict[str, int]:
    parts = line.split()
    return {k: int(v) for k, v in zip(parts[::2], parts[1::2])}


def run(transport: str, server_options: list[str], retries: int, calls: int = CALLS,
        seed: int = SEED) -> dict:
    server_port, proxy_port = free_port(), free_port()
    faults = UDP_FAULTS if transport == "udp" else TCP_FAULTS
    server = start(["./server", str(server_port), *server_options], "ledger on")
    proxy = start([sys.executable, "proxy.py", str(proxy_port), str(server_port),
                   "--seed", str(seed), *faults], "proxy")
    try:
        out = subprocess.run(["./client", str(proxy_port), transport, str(calls), str(retries)],
                             cwd=HERE, capture_output=True, text=True, check=True, timeout=600)
        result = words(out.stdout)
        stats = subprocess.run(["./client", str(server_port), "stats"], cwd=HERE,
                               capture_output=True, text=True, check=True, timeout=10)
        result.update(words(stats.stdout))
    finally:
        proxy.send_signal(signal.SIGTERM)
        result_proxy = json.loads(proxy.communicate(timeout=10)[0].strip().splitlines()[-1])
        server.kill()
        server.wait()
    result["never"] = calls - result["distinct"]
    result["proxy"] = result_proxy
    return result


def semantics(r: dict) -> str:
    if r["repeated"] == 0 and r["never"] == 0:
        return "exactly once"
    if r["repeated"] == 0:
        return "at most once"
    if r["never"] == 0:
        return "at least once"
    return "neither"


def main() -> None:
    print(f"{CALLS} calls per row, proxy seed {SEED}; "
          f"UDP faults: {' '.join(UDP_FAULTS)}; TCP faults: {' '.join(TCP_FAULTS)}\n")
    print("| Transport | Server | Client retries | Done | Failed | Applied | Twice | Never | Observed |")
    print("|---|---|---|---|---|---|---|---|---|")
    for transport, options, retries in ROWS:
        r = run(transport, options, retries)
        print(f"| {transport.upper()} | {' '.join(options) or 'plain'} | {retries} | {r['done']} | "
              f"{r['failed']} | {r['value']} | {r['repeated']} | {r['never']} | {semantics(r)} |",
              flush=True)


if __name__ == "__main__":
    os.chdir(HERE)
    main()
