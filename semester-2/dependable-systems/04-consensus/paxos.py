"""Single-decree Paxos (Lamport, "Paxos Made Simple", 2001) in a seeded adversarial simulator.

The network is a bag of in-flight messages. At every step a seeded random scheduler either
delivers any message (so messages are delayed and reordered), drops one, duplicates one,
crashes or recovers an acceptor, or makes a proposer time out and start a new ballot.
Acceptors keep `promised` and `accepted` on stable storage, so they survive a crash.

Two deliberately broken variants show why each rule of the protocol is needed:
  ignore_accepted     the proposer proposes its own value even if a promise reported an
                      earlier accepted value (breaks the phase-1 rule).
  forget_on_recover   the acceptor keeps its promise and vote only in RAM and loses them
                      on recovery.
"""
import random
import sys
from collections import defaultdict, namedtuple

# src/dst are names such as "P0", "A2", "L1". For a promise, `value` carries the acceptor's
# last accepted (ballot, value) pair, or None.
Msg = namedtuple("Msg", "kind src dst ballot value")


class Acceptor:
    def __init__(self, name, forget_on_recover=False):
        self.name = name
        self.promised = 0      # highest ballot promised; stable storage
        self.accepted = None   # (ballot, value) last accepted; stable storage
        self.up = True
        self.forget_on_recover = forget_on_recover

    def recover(self):
        self.up = True
        if self.forget_on_recover:
            # BUG: state kept only in RAM. A promise or vote that does not survive a crash
            # is no promise, and a later proposer can no longer see the value it voted for.
            self.promised, self.accepted = 0, None


class Proposer:
    def __init__(self, index, n_proposers, value, ignore_accepted=False):
        self.index, self.n_proposers, self.value = index, n_proposers, value
        self.name = f"P{index}"
        self.round = 0
        self.ballot = 0
        self.promises = {}
        self.sent_accept = False
        self.ignore_accepted = ignore_accepted

    def new_ballot(self):
        # Ballots of different proposers never collide: round * n + index.
        self.round += 1
        self.ballot = self.round * self.n_proposers + self.index
        self.promises, self.sent_accept = {}, False
        return self.ballot

    def on_promise(self, acceptor, ballot, accepted, majority):
        """Return the value to send in phase 2 once a majority promised, else None."""
        if ballot != self.ballot or self.sent_accept:
            return None
        self.promises[acceptor] = accepted
        if len(self.promises) < majority:
            return None
        self.sent_accept = True
        reported = [a for a in self.promises.values() if a is not None]
        if reported and not self.ignore_accepted:
            # The heart of Paxos: some value may already be chosen at a lower ballot, and if
            # so, the highest-numbered accepted proposal in any majority carries it.
            return max(reported)[1]
        return self.value


class Learner:
    def __init__(self, name):
        self.name = name
        self.votes = defaultdict(set)  # (ballot, value) -> acceptors that accepted it
        self.learned = set()

    def on_accepted(self, acceptor, ballot, value, majority):
        self.votes[ballot, value].add(acceptor)
        if len(self.votes[ballot, value]) >= majority:
            self.learned.add(value)


class Paxos:
    def __init__(self, seed, n_acceptors=3, n_proposers=2, n_learners=2,
                 ignore_accepted=False, forget_on_recover=False):
        self.rng = random.Random(seed)
        self.acceptors = {f"A{i}": Acceptor(f"A{i}", forget_on_recover) for i in range(n_acceptors)}
        self.proposers = {f"P{i}": Proposer(i, n_proposers, f"v{i}", ignore_accepted)
                          for i in range(n_proposers)}
        self.learners = {f"L{i}": Learner(f"L{i}") for i in range(n_learners)}
        self.majority = n_acceptors // 2 + 1
        self.net = []
        self.trace = []
        # Ghost state, seen only by the checker: who accepted what at each ballot.
        self.votes = defaultdict(set)
        self.value_at = {}

    def send_all(self, src, kind, ballot, value, group):
        self.net += [Msg(kind, src, dst, ballot, value) for dst in group]

    def start(self, proposer):
        b = proposer.new_ballot()
        self.trace.append(f"{proposer.name} starts ballot {b}")
        self.send_all(proposer.name, "prepare", b, None, self.acceptors)

    def deliver(self, m):
        self.net.remove(m)
        if m.dst in self.acceptors and not self.acceptors[m.dst].up:
            self.trace.append(f"lost (dst down) {fmt(m)}")
            return
        self.trace.append(f"deliver {fmt(m)}")
        if m.kind == "prepare":
            a = self.acceptors[m.dst]
            if m.ballot >= a.promised:
                a.promised = m.ballot
                self.net.append(Msg("promise", a.name, m.src, m.ballot, a.accepted))
        elif m.kind == "accept":
            a = self.acceptors[m.dst]
            if m.ballot >= a.promised:
                a.promised, a.accepted = m.ballot, (m.ballot, m.value)
                self.votes[m.ballot].add(a.name)
                self.value_at[m.ballot] = m.value
                self.send_all(a.name, "accepted", m.ballot, m.value, self.learners)
        elif m.kind == "promise":
            p = self.proposers[m.dst]
            v = p.on_promise(m.src, m.ballot, m.value, self.majority)
            if v is not None:
                self.send_all(p.name, "accept", m.ballot, v, self.acceptors)
        elif m.kind == "accepted":
            self.learners[m.dst].on_accepted(m.src, m.ballot, m.value, self.majority)

    def step(self):
        r = self.rng.random()
        down = [a for a in self.acceptors.values() if not a.up]
        up = [a for a in self.acceptors.values() if a.up]
        if self.net and r < 0.60:
            self.deliver(self.rng.choice(self.net))
        elif self.net and r < 0.68:
            m = self.rng.choice(self.net)
            self.net.remove(m)
            self.trace.append(f"drop {fmt(m)}")
        elif self.net and r < 0.74:
            m = self.rng.choice(self.net)
            self.net.append(m)
            self.trace.append(f"duplicate {fmt(m)}")
        elif up and r < 0.80:
            a = self.rng.choice(up)
            a.up = False
            self.trace.append(f"{a.name} crashes")
        elif down and r < 0.88:
            a = self.rng.choice(down)
            a.recover()
            self.trace.append(f"{a.name} recovers (promised={a.promised}, accepted={a.accepted})")
        else:
            self.start(self.rng.choice(list(self.proposers.values())))

    def chosen(self):
        """A value is chosen once a majority of acceptors accepted it at the same ballot."""
        return {self.value_at[b] for b, who in self.votes.items() if len(who) >= self.majority}

    def decided(self):
        """Everything anyone considers decided: chosen values and what learners learned."""
        out = self.chosen()
        for learner in self.learners.values():
            out |= learner.learned
        return out

    def safe(self):
        return len(self.decided()) <= 1

    def run(self, steps):
        """Run until `steps` are done or safety is violated. Return True if still safe."""
        for _ in range(steps):
            self.step()
            if not self.safe():
                return False
        return True


def fmt(m):
    payload = "" if m.value is None else f", {m.value}"
    return f"{m.kind}({m.ballot}{payload}) {m.src}->{m.dst}"


def search(seeds, steps=150, **variant):
    """Run every seed; return the violating run with the shortest trace, or None."""
    worst = None
    for seed in seeds:
        sim = Paxos(seed, **variant)
        if not sim.run(steps) and (worst is None or len(sim.trace) < len(worst.trace)):
            worst = sim
            worst.seed = seed
    return worst


def duel(rounds):
    """Duelling proposers: a fair, loss-free schedule in which no value is ever chosen.

    Each proposer's prepare overtakes the other's accept requests, so every accept is
    rejected and both retry with a higher ballot, forever. Return the simulator.
    """
    sim = Paxos(seed=0)
    p, q = sim.proposers.values()

    def flush(pred):
        while any(pred(m) for m in sim.net):
            sim.deliver(next(m for m in sim.net if pred(m)))

    sim.start(p)
    flush(lambda m: m.kind in ("prepare", "promise"))
    for _ in range(rounds):
        sim.start(q)
        flush(lambda m: m.kind in ("prepare", "promise"))       # q gets promises
        flush(lambda m: m.kind == "accept" and m.src == p.name)  # p's accepts now rejected
        p, q = q, p
    return sim


def main():
    seeds = range(2000)
    for label, variant in [("correct Paxos", {}),
                           ("proposer ignores accepted values", {"ignore_accepted": True}),
                           ("acceptor forgets its state on recovery", {"forget_on_recover": True})]:
        bad = search(seeds, **variant)
        if bad is None:
            print(f"{label}: safe in all {len(seeds)} seeds")
            continue
        print(f"{label}: two values decided {sorted(bad.decided())}, seed {bad.seed}, "
              f"{len(bad.trace)} events:")
        for i, event in enumerate(bad.trace, 1):
            print(f"  {i:3} {event}")
    sim = duel(rounds=20)
    print(f"duelling proposers: 20 rounds, ballots up to "
          f"{max(p.ballot for p in sim.proposers.values())}, chosen={sim.chosen() or 'nothing'}")


if __name__ == "__main__":
    sys.exit(main())
