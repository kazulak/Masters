import pytest

import eraser
import happens_before

BASIC = dict(states=False, rw_locks=False)


def racy(races):
    return {r[0] for r in races}


def test_disciplined_locking_is_silent():
    trace = [("T1", "lock", "m"), ("T1", "write", "x"), ("T1", "unlock", "m"),
             ("T2", "lock", "m"), ("T2", "read", "x"), ("T2", "write", "x"), ("T2", "unlock", "m")]
    assert eraser.find_races(trace) == []
    assert eraser.find_races(trace, **BASIC) == []


def test_two_different_locks_empty_the_lockset():
    # Figure 1 of the paper: each thread holds a lock, but not the same one.
    trace = [("T1", "lock", "mu1"), ("T1", "write", "v"), ("T1", "unlock", "mu1"),
             ("T2", "lock", "mu2"), ("T2", "write", "v"), ("T2", "unlock", "mu2")]
    assert eraser.find_races(trace, **BASIC) == [eraser.Race("v", 4, "T2", "write")]
    # With the state machine, C(v) starts at T2's {mu2}; T1's next access empties it.
    again = trace + [("T1", "lock", "mu1"), ("T1", "write", "v"), ("T1", "unlock", "mu1")]
    assert eraser.find_races(trace) == []
    assert eraser.find_races(again) == [eraser.Race("v", 7, "T1", "write")]


def test_lockset_finds_a_race_that_this_interleaving_hides():
    # Figure 2 of the paper: y is never locked, but in this run T1's release
    # of mu precedes T2's acquire, so happens-before sees y as ordered.
    trace = [("T1", "write", "y"), ("T1", "lock", "mu"), ("T1", "write", "v"), ("T1", "unlock", "mu"),
             ("T2", "lock", "mu"), ("T2", "write", "v"), ("T2", "unlock", "mu"), ("T2", "write", "y")]
    assert racy(happens_before.find_races(trace)) == set()
    assert racy(eraser.find_races(trace)) == {"y"}
    # The other interleaving: now both detectors see it.
    swapped = trace[4:7] + [("T2", "write", "y")] + trace[:4]
    assert racy(happens_before.find_races(swapped)) == {"y"}
    assert racy(eraser.find_races(swapped)) == {"y"}


def test_initialization_without_locks_needs_the_state_machine():
    trace = [("T1", "write", "x"), ("T1", "write", "x"),  # T1 initializes alone
             ("T1", "lock", "m"), ("T1", "unlock", "m"),
             ("T2", "lock", "m"), ("T2", "write", "x"), ("T2", "unlock", "m"),
             ("T3", "lock", "m"), ("T3", "write", "x"), ("T3", "unlock", "m")]
    assert racy(eraser.find_races(trace, **BASIC)) == {"x"}  # false positive
    assert eraser.find_races(trace) == []


def test_read_only_sharing_is_silent_until_someone_writes():
    reads = [("T1", "write", "cfg"), ("T2", "read", "cfg"), ("T3", "read", "cfg")]
    assert eraser.find_races(reads) == []
    assert eraser.find_races(reads + [("T3", "write", "cfg")]) == [eraser.Race("cfg", 3, "T3", "write")]


@pytest.mark.parametrize("writer_mode, expected", [("lock", set()), ("rlock", {"t"})])
def test_write_under_a_read_lock_is_a_race(writer_mode, expected):
    trace = [("T1", "rlock", "rw"), ("T1", "read", "t"), ("T1", "unlock", "rw"),
             ("T2", "rlock", "rw"), ("T2", "read", "t"), ("T2", "unlock", "rw"),
             ("T3", writer_mode, "rw"), ("T3", "write", "t"), ("T3", "unlock", "rw")]
    assert racy(eraser.find_races(trace)) == expected
    # Without the refinement, any mode counts as holding rw: the bug is missed.
    assert eraser.find_races(trace, rw_locks=False) == []


def test_ownership_transfer_is_a_false_positive():
    # T1 fills a job and passes it through a locked queue; T2 then owns it.
    # The program is correct and happens-before agrees, but Eraser cannot
    # know that nobody touches the job any more after the hand-off.
    trace = [("T1", "write", "job"), ("T1", "lock", "q"), ("T1", "write", "queue"), ("T1", "unlock", "q"),
             ("T2", "lock", "q"), ("T2", "read", "queue"), ("T2", "unlock", "q"), ("T2", "write", "job")]
    assert racy(happens_before.find_races(trace)) == set()
    assert racy(eraser.find_races(trace)) == {"job"}


def test_atomicity_violation_is_a_false_negative():
    # Each access holds m, so the discipline holds, yet two read-then-write
    # sequences in separate critical sections can lose an update.
    def increment(t):
        return [(t, "lock", "m"), (t, "read", "n"), (t, "unlock", "m"),
                (t, "lock", "m"), (t, "write", "n"), (t, "unlock", "m")]
    t1, t2 = increment("T1"), increment("T2")
    lost_update = t1[:3] + t2[:3] + t1[3:] + t2[3:]
    assert eraser.find_races(lost_update) == []
