from checker import Run, check, lock
from examples import (counter, divide, growth, locked_increment, move_atomic, move_split,
                      mutual_exclusion, philosophers, point, set_divisor, unsafe_increment)


def test_lost_update_is_found():
    result = counter(unsafe_increment)
    assert result.verdict == "assertion violation"
    assert 'x=1' in str(result).splitlines()[-1]  # the counterexample ends with x == 1, not 2


def test_locked_counter_is_verified():
    assert counter(locked_increment, n=3).verdict == "verified"


def test_counterexample_replays_to_the_failure():
    result = counter(unsafe_increment)
    run = Run(result.threads, result.init)
    for t in result.path:
        run.step(t)
    assert all(run.done) and run.s["x"] == 1


def test_philosophers_deadlock_and_ordered_forks_do_not():
    result = philosophers(n=3)
    assert result.verdict == "deadlock"
    assert result.message.count("waits for fork") == 3
    assert philosophers(n=3, ordered=True).verdict == "verified"


def test_peterson():
    # The spin loop makes the state graph cyclic: without the visited set this would not end.
    assert mutual_exclusion().verdict == "verified"
    broken = mutual_exclusion(broken=True)
    assert broken.verdict == "assertion violation"
    assert "both threads" in broken.message


def test_high_level_data_race():
    result = point(move_split)
    assert result.verdict == "assertion violation"
    assert "(1, 0)" in result.message
    assert point(move_atomic).verdict == "verified"


def test_runtime_error_is_reported():
    result = check([set_divisor, divide], {"d": 1, "q": 0})
    assert result.verdict == "error" and "ZeroDivisionError" in result.message


def test_lock_held_forever_by_one_thread_is_a_deadlock():
    def forgets_to_unlock(s):
        yield lock("m")

    def needs_lock(s):
        yield lock("m")
        s.unlock("m")

    assert check([forgets_to_unlock, needs_lock], {}).verdict == "deadlock"


def test_state_space_grows_with_threads():
    sizes = growth(4)
    assert [n for n, _, _ in sizes] == [1, 2, 3, 4]
    assert all(a[1] < b[1] and a[2] < b[2] for a, b in zip(sizes, sizes[1:]))
