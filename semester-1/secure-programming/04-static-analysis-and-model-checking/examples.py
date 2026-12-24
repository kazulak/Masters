"""Small concurrent programs, each in a broken and a correct version. Run: python examples.py"""

from functools import partial

from checker import check, lock


# Lost update: x += 1 is a read and a write, and another thread can run in between.

def unsafe_increment(s):
    t = s["x"]
    yield
    s["x"] = t + 1


def locked_increment(s):
    yield lock("m")
    t = s["x"]
    yield
    s["x"] = t + 1
    s.unlock("m")


def counter(increment, n=2):
    return check([increment] * n, {"x": 0}, final=lambda v: v["x"] == n)


# Dining philosophers: each takes a left and a right fork (lock).

def philosopher(s, first, second):
    yield lock(f"fork{first}")
    yield lock(f"fork{second}")
    s["meals"] += 1
    s.unlock(f"fork{second}")
    s.unlock(f"fork{first}")


def philosophers(n=3, ordered=False):
    seats = [(i, (i + 1) % n) for i in range(n)]
    if ordered:  # a global lock order makes a cycle of waiting threads impossible
        seats = [(min(pair), max(pair)) for pair in seats]
    threads = [partial(philosopher, first=a, second=b) for a, b in seats]
    return check(threads, {"meals": 0}, final=lambda v: v["meals"] == n)


# A plain runtime error: the divisor can be zero in one interleaving only.

def set_divisor(s):
    s["d"] = 0
    yield
    s["d"] = 2


def divide(s):
    d = s["d"]
    yield
    s["q"] = 10 // d


def growth(max_threads=5):
    """States explored for n counter threads, with and without the lock (no property checked)."""
    return [(n, check([unsafe_increment] * n, {"x": 0}).states,
             check([locked_increment] * n, {"x": 0}).states) for n in range(1, max_threads + 1)]


if __name__ == "__main__":
    for title, result in [
        ("counter, unsafe", counter(unsafe_increment)),
        ("counter, locked", counter(locked_increment)),
        ("philosophers, left then right", philosophers()),
        ("philosophers, ordered forks", philosophers(ordered=True)),
        ("division", check([set_divisor, divide], {"d": 1, "q": 0})),
    ]:
        print(f"== {title}\n{result}\n")
    print("threads  states (unsafe)  states (locked)")
    for n, unsafe, locked in growth():
        print(f"{n:>7}  {unsafe:>14}  {locked:>15}")
