"""Master and workers that share nothing but a tuple space: count primes below LIMIT.

    python server.py &
    python primes.py tcp://localhost:5570 4 100000

The master splits [2, LIMIT) into ranges and puts one ("task", lo, hi) tuple
per range; each worker process takes tasks, counts the primes in its range and
puts ("result", lo, count). No worker knows how many others there are: they
stop when they take the ("task", -1, -1) poison tuple, one per worker.
"""
import multiprocessing as mp
import sys

from client import RemoteSpace

CHUNK = 5000


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def worker(endpoint: str) -> None:
    space = RemoteSpace(endpoint)
    while True:
        _, lo, hi = space.in_(("task", int, int))
        if lo < 0:
            break
        space.out(("result", lo, sum(is_prime(n) for n in range(lo, hi))))
    space.close()


def master(endpoint: str, workers: int, limit: int) -> int:
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(endpoint,)) for _ in range(workers)]
    for p in procs:
        p.start()
    space = RemoteSpace(endpoint)
    ranges = [(lo, min(lo + CHUNK, limit)) for lo in range(2, limit, CHUNK)]
    for lo, hi in ranges:
        space.out(("task", lo, hi))
    total = sum(space.in_(("result", int, int))[2] for _ in ranges)
    for _ in procs:
        space.out(("task", -1, -1))
    for p in procs:
        p.join()
    space.close()
    return total


if __name__ == "__main__":
    endpoint, workers, limit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    print(f"{master(endpoint, workers, limit)} primes below {limit}")
