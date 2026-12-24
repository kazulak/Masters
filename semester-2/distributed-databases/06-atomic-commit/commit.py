"""Two-phase and three-phase commit as deterministic scenario scripts.

No threads and no real network: each protocol is a straight-line script, and a
scenario says where it is cut short.

    crash_after=k  the coordinator crashes after sending its phase-2 message
                   (2PC: the decision, 3PC: pre-commit) to the first k
                   participants. None means it never crashes.
    cut={...}      these participants are partitioned away from everyone else
                   right after the votes are collected. They receive nothing more.

After the script, every group of sites that can still talk runs the protocol's
termination rule on timeout. The outcome says what every site decided, whether
anyone is stuck, and whether atomicity held.
"""

from dataclasses import dataclass, field

INITIAL, WAIT, READY, PRECOMMIT = "INITIAL", "WAIT", "READY", "PRECOMMIT"
COMMIT, ABORT, BLOCKED = "COMMIT", "ABORT", "BLOCKED"


@dataclass
class Site:
    name: str
    state: str = INITIAL
    up: bool = True
    log: list[str] = field(default_factory=list)

    def force(self, record: str, state: str) -> None:
        # A forced write reaches stable storage *before* the site sends the next
        # message. After a crash, recovery reads the last record and must act
        # consistently with every message the site has already sent.
        self.log.append(record)
        self.state = state


@dataclass
class Outcome:
    coordinator: Site
    participants: list[Site]

    @property
    def decisions(self) -> dict[str, str]:
        """Final state per live participant; BLOCKED if it cannot decide."""
        return {p.name: p.state if p.state in (COMMIT, ABORT) else BLOCKED
                for p in self.participants}

    @property
    def blocked(self) -> bool:
        return BLOCKED in self.decisions.values()

    @property
    def atomic(self) -> bool:
        """Atomicity: no two sites (coordinator included) reach different decisions."""
        states = {s.state for s in [self.coordinator, *self.participants]}
        return not (COMMIT in states and ABORT in states)


def _vote(c: Site, ps: list[Site], votes: dict[str, bool]) -> None:
    c.force("begin_commit", WAIT)  # so a recovering coordinator knows who took part
    for p in ps:
        if votes[p.name]:
            # Forced before the yes vote leaves: from now on the participant has
            # promised to commit if told to, and must remember that across a crash.
            p.force("ready", READY)
        else:
            # A no voter may abort at once: it knows the outcome is abort.
            p.force("abort", ABORT)


def _send(c: Site, ps: list[Site], record: str, state: str, crash_after) -> None:
    """Deliver one phase-2 message to each participant in order, maybe crashing midway."""
    for i, p in enumerate(ps):
        if crash_after is not None and i == crash_after:
            break
        if p.state != state:  # a no voter has already logged its abort
            p.force(record, state)
    if crash_after is not None:
        c.up = False


def _groups(c: Site, ps: list[Site], cut: set[str]) -> list[list[Site]]:
    """Sets of live sites that can still exchange messages."""
    main = [s for s in [c, *ps] if s.up and s.name not in cut]
    return [g for g in (main, [p for p in ps if p.name in cut]) if g]


def two_phase_commit(votes: dict[str, bool], crash_after=None, cut=frozenset()) -> Outcome:
    c, ps = Site("C"), [Site(n) for n in votes]
    _vote(c, ps, votes)
    reachable = [p for p in ps if p.name not in cut]
    decision = COMMIT if all(votes.values()) else ABORT
    # The coordinator forces its decision before telling anyone, so that after a
    # restart it gives the same answer to every participant that asks.
    c.force(decision.lower(), decision)
    _send(c, reachable, decision.lower(), decision, crash_after)
    for group in _groups(c, ps, cut):
        _terminate_2pc(group)
    return Outcome(c, ps)


def _terminate_2pc(group: list[Site]) -> None:
    """Cooperative termination: an uncertain site asks everyone it can reach."""
    states = {s.state for s in group}
    if COMMIT in states:
        outcome = COMMIT
    elif ABORT in states or INITIAL in states:  # an INITIAL site never voted yes
        outcome = ABORT
    else:
        # Everyone reachable is READY. The decision may exist only at the crashed
        # coordinator (or across the partition). Committing could contradict an
        # abort, aborting could contradict a commit: the only safe move is to wait.
        return
    for s in group:
        if s.state == READY:
            s.force(outcome.lower(), outcome)


def three_phase_commit(votes: dict[str, bool], crash_after=None, cut=frozenset()) -> Outcome:
    c, ps = Site("C"), [Site(n) for n in votes]
    _vote(c, ps, votes)
    reachable = [p for p in ps if p.name not in cut]
    if not all(votes.values()):
        c.force("abort", ABORT)
        _send(c, reachable, "abort", ABORT, crash_after)
    else:
        # The extra phase: nobody commits until *everyone* is known to be prepared.
        c.force("precommit", PRECOMMIT)
        _send(c, reachable, "precommit", PRECOMMIT, crash_after)
        if c.up:
            # Missing acks time out. Under the crash-only assumption a silent
            # participant has crashed and will learn the outcome on recovery,
            # so the coordinator goes ahead. Under a partition this is the bug.
            c.force("commit", COMMIT)
            _send(c, reachable, "commit", COMMIT, None)
    for group in _groups(c, ps, cut):
        _terminate_3pc(group)
    return Outcome(c, ps)


def _terminate_3pc(group: list[Site]) -> None:
    """Skeen's termination protocol, run by a new coordinator elected in the group."""
    states = {s.state for s in group}
    if COMMIT in states:
        outcome = COMMIT
    elif ABORT in states:
        outcome = ABORT
    elif PRECOMMIT in states:
        # Someone got pre-commit, so all voted yes. Move the READY ones to
        # PRECOMMIT first, then commit: the same two steps the coordinator takes.
        for s in group:
            if s.state == READY:
                s.force("precommit", PRECOMMIT)
        outcome = COMMIT
    else:
        # All READY. No site can have committed: the coordinator commits only
        # after every participant acknowledged pre-commit. So abort is safe,
        # *if* "I cannot hear them" really means "they crashed".
        outcome = ABORT
    for s in group:
        if s.state in (READY, PRECOMMIT, WAIT):
            s.force(outcome.lower(), outcome)


SCENARIOS = {
    "2PC happy path": (two_phase_commit, dict(votes={"P1": True, "P2": True, "P3": True})),
    "2PC one no vote": (two_phase_commit, dict(votes={"P1": True, "P2": False, "P3": True})),
    "2PC crash, nobody told": (two_phase_commit, dict(votes={"P1": True, "P2": True, "P3": True}, crash_after=0)),
    "2PC crash, P1 told": (two_phase_commit, dict(votes={"P1": True, "P2": True, "P3": True}, crash_after=1)),
    "2PC crash, P2 voted no": (two_phase_commit, dict(votes={"P1": True, "P2": False, "P3": True}, crash_after=0)),
    "2PC partition": (two_phase_commit, dict(votes={"P1": True, "P2": True, "P3": True}, cut={"P2", "P3"})),
    "3PC happy path": (three_phase_commit, dict(votes={"P1": True, "P2": True, "P3": True})),
    "3PC crash, nobody pre-committed": (three_phase_commit, dict(votes={"P1": True, "P2": True, "P3": True}, crash_after=0)),
    "3PC crash, P1 pre-committed": (three_phase_commit, dict(votes={"P1": True, "P2": True, "P3": True}, crash_after=1)),
    "3PC partition": (three_phase_commit, dict(votes={"P1": True, "P2": True, "P3": True}, cut={"P2", "P3"})),
}


if __name__ == "__main__":
    for title, (protocol, args) in SCENARIOS.items():
        out = protocol(**args)
        print(f"== {title}: blocked={out.blocked} atomic={out.atomic}")
        for s in [out.coordinator, *out.participants]:
            status = s.state if s.up else f"{s.state} (crashed)"
            print(f"  {s.name:3} {status:20} log: {', '.join(s.log)}")
