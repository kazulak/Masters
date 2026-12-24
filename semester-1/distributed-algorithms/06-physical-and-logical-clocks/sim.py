"""A deterministic discrete-event simulator for message passing.

There is no real time and no threads: one priority queue of (time, seq, action)
is processed in order. All randomness (message delays, schedules) comes from one
seeded generator, so a seed always reproduces the same execution.
Channels are reliable but not FIFO: every message gets its own random delay.
"""

import heapq
import random


class Sim:
    def __init__(self, seed, min_delay=1, max_delay=10):
        self.rng = random.Random(seed)
        self.now = 0
        self.nodes = {}          # node id -> object with receive(src, msg)
        self.messages = 0        # total messages sent, for complexity counts
        self.delay = (min_delay, max_delay)
        self.stopped = False
        self._queue = []
        self._seq = 0            # tie-breaker: equal times run in scheduling order

    def at(self, delay, action, *args):
        """Run action(*args) `delay` time units from now."""
        self._seq += 1
        heapq.heappush(self._queue, (self.now + delay, self._seq, action, args))

    def send(self, src, dst, msg):
        self.messages += 1
        delay = self.rng.randint(*self.delay)
        self.at(delay, self.nodes[dst].receive, src, msg)

    def stop(self):
        self.stopped = True

    def run(self, max_events=1_000_000):
        """Process events until the queue is empty, stop() is called or the budget runs out."""
        while self._queue and not self.stopped and max_events > 0:
            self.now, _, action, args = heapq.heappop(self._queue)
            action(*args)
            max_events -= 1
