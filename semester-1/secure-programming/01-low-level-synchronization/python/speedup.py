"""The same CPU-bound work on 1 thread and split over 4 threads.

With the GIL only one thread runs Python bytecode at a time, so 4 threads take
about as long as 1. On the free-threaded build they run in parallel.
"""

import os
import threading
import time

from counter import build

TOTAL = 8_000_000


def work(n: int) -> int:
    s = 0
    for i in range(n):
        s += i * i % 7
    return s


def timed(threads: int) -> float:
    ts = [threading.Thread(target=work, args=(TOTAL // threads,)) for _ in range(threads)]
    start = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - start


if __name__ == "__main__":
    print(f"{build()}, {os.cpu_count()} logical CPUs, {TOTAL} iterations in total")
    one, four = timed(1), timed(4)
    print(f"1 thread  {one:.2f} s")
    print(f"4 threads {four:.2f} s  speed-up {one / four:.1f}x")
