"""Messages and throughput per monitor entry: central coordinator vs Suzuki-Kasami token.

Each active process enters the monitor ROUNDS times with nothing to do inside,
so the numbers measure the protocol. All processes start together. Between
entries a process yields the CPU once (sleep(0)); the last table leaves that
out. Prints Markdown tables.

Expected messages per entry: 3 for the coordinator (ENTER, GRANT, EXIT). For
the token, N (N - 1 requests plus the token) when every entry needs the token
from someone else, and 0 when the token is already here.
"""
import os
import platform

import cluster
import workloads

ROUNDS = 200


def row(kind: str, n: int, active: int, think: float | None) -> str:
    results, messages = cluster.run(kind, n, workloads.count, ROUNDS, active, think,
                                    initial_state={"count": 0}, timeout=300)
    entries = active * ROUNDS
    assert max(r["seen"] for r in results) == entries
    intervals = [iv for r in results for iv in r["intervals"]]
    span = max(e for _, e in intervals) - min(s for s, _ in intervals)
    return f"| {n} | {active} | {kind} | {messages / entries:.2f} | {entries / span:,.0f} |"


def main() -> None:
    header = ("| Processes | Active | Monitor | Messages per entry | Entries per second |\n"
              "|---|---|---|---|---|")
    print(f"{ROUNDS} entries per active process; {os.cpu_count()} CPUs, "
          f"Python {platform.python_version()}\n")
    print(header)
    for n, active in [(2, 2), (4, 4), (8, 8), (8, 1)]:
        for kind in ("central", "token"):
            print(row(kind, n, active, 0.0), flush=True)
    print("\nNo yield between entries:\n")
    print(header)
    for n in (2, 4, 8):
        print(row("token", n, n, None), flush=True)


if __name__ == "__main__":
    main()
