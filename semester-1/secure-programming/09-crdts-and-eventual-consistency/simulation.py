"""A hostile gossip network for state-based replicas.

A message is a snapshot of the sender's whole state. The network duplicates messages, delivers
them in any order and delays them arbitrarily (a message may sit in an inbox while newer ones
overtake it). It never loses a message for good: `quiesce` delivers everything still pending and
then lets every replica send its state to every other one. Under these assumptions a CRDT must
converge to a state that contains every update. A merge that is not a join has no such guarantee.
"""

import copy


class Network:
    def __init__(self, replicas, rng):
        self.replicas = replicas  # list of objects with a .merge(other) method
        self.inboxes = [[] for _ in replicas]
        self.rng = rng

    def send(self, src, dst):
        snapshot = copy.deepcopy(self.replicas[src])
        copies = self.rng.choice([1, 1, 2, 3])  # duplicates
        self.inboxes[dst].extend(snapshot for _ in range(copies))

    def deliver_one(self, dst):
        if self.inboxes[dst]:
            # Any pending message, not the oldest: reordering and delay.
            msg = self.inboxes[dst].pop(self.rng.randrange(len(self.inboxes[dst])))
            self.replicas[dst] = self.replicas[dst].merge(msg)

    def random_step(self, local_op):
        """One random event: a local operation, a send or a delivery."""
        n = len(self.replicas)
        kind = self.rng.random()
        if kind < 0.5:
            local_op(self.rng.randrange(n))
        elif kind < 0.8:
            src = self.rng.randrange(n)
            self.send(src, self.rng.choice([d for d in range(n) if d != src]))
        else:
            self.deliver_one(self.rng.randrange(n))

    def quiesce(self):
        """Deliver everything pending, then one all-to-all exchange of current states."""
        for dst in range(len(self.replicas)):
            while self.inboxes[dst]:
                self.deliver_one(dst)
        n = len(self.replicas)
        for src in range(n):
            for dst in range(n):
                if src != dst:
                    self.send(src, dst)
        for dst in range(n):
            while self.inboxes[dst]:
                self.deliver_one(dst)
