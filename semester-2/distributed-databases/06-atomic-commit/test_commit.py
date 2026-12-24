from commit import (ABORT, BLOCKED, COMMIT, three_phase_commit,
                    two_phase_commit)

YES = {"P1": True, "P2": True, "P3": True}
ONE_NO = {"P1": True, "P2": False, "P3": True}


def everyone(outcome):
    return set(outcome.decisions.values())


def test_2pc_happy_path_commits_and_logs_in_order():
    out = two_phase_commit(YES)
    assert everyone(out) == {COMMIT} and out.atomic
    assert out.coordinator.log == ["begin_commit", "commit"]
    assert all(p.log == ["ready", "commit"] for p in out.participants)


def test_2pc_single_no_vote_aborts_everyone():
    out = two_phase_commit(ONE_NO)
    assert everyone(out) == {ABORT} and out.atomic
    assert out.participants[1].log == ["abort"]  # never entered READY


def test_2pc_blocks_when_coordinator_crashes_before_telling_anyone():
    out = two_phase_commit(YES, crash_after=0)
    assert out.blocked
    assert everyone(out) == {BLOCKED}
    # The decision exists, but only in the crashed coordinator's log.
    assert out.coordinator.log[-1] == "commit" and not out.coordinator.up


def test_2pc_termination_helps_when_one_participant_knows():
    out = two_phase_commit(YES, crash_after=1)
    assert not out.blocked and everyone(out) == {COMMIT}


def test_2pc_no_voter_knows_the_outcome_so_nobody_blocks():
    out = two_phase_commit(ONE_NO, crash_after=0)
    assert not out.blocked and everyone(out) == {ABORT}


def test_2pc_partition_blocks_the_cut_side_but_stays_atomic():
    out = two_phase_commit(YES, cut={"P2", "P3"})
    assert out.decisions == {"P1": COMMIT, "P2": BLOCKED, "P3": BLOCKED}
    assert out.atomic


def test_3pc_happy_path_has_an_extra_round():
    out = three_phase_commit(YES)
    assert everyone(out) == {COMMIT}
    assert out.coordinator.log == ["begin_commit", "precommit", "commit"]
    assert all(p.log == ["ready", "precommit", "commit"] for p in out.participants)


def test_3pc_same_crash_does_not_block_and_aborts():
    out = three_phase_commit(YES, crash_after=0)
    assert not out.blocked and everyone(out) == {ABORT} and out.atomic


def test_3pc_crash_after_one_precommit_commits():
    out = three_phase_commit(YES, crash_after=1)
    assert not out.blocked and everyone(out) == {COMMIT} and out.atomic
    assert out.participants[2].log == ["ready", "precommit", "commit"]


def test_3pc_single_no_vote_aborts():
    out = three_phase_commit(ONE_NO, crash_after=0)
    assert not out.blocked and everyone(out) == {ABORT}


def test_3pc_partition_violates_atomicity():
    out = three_phase_commit(YES, cut={"P2", "P3"})
    assert out.decisions == {"P1": COMMIT, "P2": ABORT, "P3": ABORT}
    assert not out.blocked
    assert not out.atomic
