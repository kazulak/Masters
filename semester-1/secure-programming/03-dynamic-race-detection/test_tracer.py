import threading

import pytest

import demo
import eraser
from tracer import Shared, Trace, TracedLock

BASIC = dict(states=False, rw_locks=False)


def racy(races):
    return {r[0] for r in races}


def run_concurrently(*bodies):
    threads = [threading.Thread(target=b, name=f"T{i}") for i, b in enumerate(bodies, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


@pytest.mark.parametrize("forget", [False, True])
def test_real_threads_give_the_same_verdict_in_every_run(forget):
    # Whatever interleaving the scheduler picks, the lockset verdict is stable.
    for _ in range(20):
        trace = Trace()
        m, counter = TracedLock(trace, "m"), Shared(trace, "counter", 0)

        def careful():
            for _ in range(50):
                with m:
                    counter.set(counter.get() + 1)

        def maybe_careless():
            for _ in range(50):
                if forget:
                    counter.set(counter.get() + 1)
                else:
                    with m:
                        counter.set(counter.get() + 1)
        run_concurrently(careful, maybe_careless)
        assert racy(eraser.find_races(trace.events)) == ({"counter"} if forget else set())


def test_demo_scenarios():
    verdicts = {name: (racy(eraser.find_races(s(), **BASIC)), racy(eraser.find_races(s())))
                for name, s in demo.SCENARIOS.items()}
    assert verdicts == {
        "disciplined": (set(), set()),
        "forgotten lock": ({"counter"}, {"counter"}),
        "init, then read-only": ({"config"}, set()),
        "rw lock, writer in write mode": (set(), set()),
        "rw lock, writer in read mode": (set(), {"table"}),
        "ownership via queue": ({"job"}, {"job"}),
    }
