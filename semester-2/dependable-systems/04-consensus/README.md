# Consensus

> Part of [High-Reliability Systems](../) · single-decree Paxos under loss, duplication, reordering and crashes, two ways to break it, and why it may never terminate

## Why it matters

Replicated services (a lock service, a configuration store, a replicated log) need their copies to
agree on one value even when messages are lost and machines crash. Paxos is the protocol behind
Chubby, Spanner and many others, and Raft is a restructured Paxos. Its guarantee is precise: it is
**always safe** (never two different decisions) and **live only when the system behaves well enough**.
FLP proves that no deterministic protocol can do better in a purely asynchronous system.

## Core ideas

Roles: **proposers** suggest values, **acceptors** vote, **learners** find out what was chosen. A value
is **chosen** once a majority of acceptors has accepted it at the same ballot number.

```mermaid
sequenceDiagram
    participant P as Proposer
    participant A as Acceptors (majority)
    participant L as Learners
    P->>A: prepare(n)
    A-->>P: promise(n, last accepted (n', v') or none)
    Note over P: v = value of the highest n' reported, else own value
    P->>A: accept(n, v)
    A-->>L: accepted(n, v)
```

- **Phase 1.** An acceptor promises never to accept a ballot below `n` and reports the last proposal it
  accepted.
- **Phase 2.** The proposer must propose the value of the highest-numbered proposal reported by its
  majority. Any two majorities intersect, so if some `v` was already chosen at a lower ballot, at
  least one acceptor in the new majority reports it, and the highest report carries `v` (Lamport's
  invariant P2c). Only if nobody reports anything is the proposer free to use its own value.
- **Stable storage.** `promised` and `accepted` must survive a crash. An acceptor that forgets them
  breaks the intersection argument: its old vote no longer shows up in phase 1.
- **Liveness is not guaranteed.** Two proposers can preempt each other forever: each `prepare` with a
  higher ballot arrives just before the other's `accept` requests, which are then rejected. Paxos
  stays safe but never decides. In practice a single leader is elected (with timeouts) to make this
  unlikely.
- **FLP (Fischer, Lynch, Paterson 1985).** In an asynchronous system, where a slow process cannot be
  told apart from a crashed one, no deterministic protocol can guarantee that consensus terminates if
  even one process may crash. Some admissible schedule always keeps the system undecided. The duel
  below is such a schedule for Paxos: fair, loss-free, and endless. Real systems escape FLP by
  assuming partial synchrony or a failure detector (topic 07, consensus with ◇S), or by randomisation.

## Hands-on

| File | What it is |
|---|---|
| `paxos.py` | proposers, acceptors, learners and a seeded adversarial network; the broken variants; the duel |
| `test_paxos.py` | safety over thousands of random schedules; the bugs found by the same search; the duel |

The simulator keeps all in-flight messages in a bag. At every step a seeded scheduler delivers any of
them (delay, reordering), drops or duplicates one, crashes or recovers an acceptor, or makes a
proposer time out and start a higher ballot. After every step a checker looks at the ghost record of
all votes and at the learners: more than one decided value is a safety violation.

```bash
pip install -r requirements.txt
python paxos.py
python -m pytest -q
```

`python paxos.py` checks 2000 seeds per variant and prints the shortest counterexample it finds.
One run on one machine (Python 3.14) gave:

```
correct Paxos: safe in all 2000 seeds
proposer ignores accepted values: two values decided ['v0', 'v1'], seed 471, 34 events:
    9 deliver prepare(3) P1->A1
   10 deliver accept(2, v0) P0->A0
   13 deliver accept(2, v0) P0->A1          (rejected: A1 promised 3)
   14 deliver accept(2, v0) P0->A2          v0 is chosen by {A0, A2}
   28 deliver promise(5, (2, 'v0')) A0->P1
   30 deliver promise(5) A1->P1             majority {A0, A1}; A0 reports v0
   33 deliver accept(5, v1) P1->A0          the broken proposer sends its own v1
   34 deliver accept(5, v1) P1->A2          v1 is chosen by {A0, A2}
acceptor forgets its state on recovery: two values decided ['v0', 'v1'], seed 366, 66 events: ...
duelling proposers: 20 rounds, ballots up to 22, chosen=nothing
```

(lines abridged; the program prints every event). Ballots are `round * proposers + index`, so P0 uses
2, 4, 6, ... and P1 uses 3, 5, 7, ... and no two proposers ever share a ballot.

## Check yourself

1. In the trace above, which acceptor lies in both majorities, and what should P1 have proposed?
2. Why must an acceptor also report its accepted value, and not only promise? Make `promise` carry
   `None` always and see whether the search finds a violation.
3. Change the majority to `n_acceptors // 2` (so two "majorities" need not intersect). How quickly
   does the search find two decisions?
4. The duel is fair: every message is delivered. Which FLP assumption does it rely on, and what extra
   assumption would let a leader-based Paxos terminate?
5. Why is it safe for an acceptor to answer a duplicated `prepare(n)` again with the same promise?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Builds on [AROZ 01 System models and architectures](../../../semester-1/distributed-algorithms/): synchrony assumptions decide whether consensus is solvable (FLP)
- Builds on [RBD 06 Atomic commit: 2PC and 3PC](../../distributed-databases/06-atomic-commit/): 2PC blocks when the coordinator fails; non-blocking commit is an agreement problem

<!-- connections:end -->

## Further reading

- L. Lamport, *Paxos Made Simple*, ACM SIGACT News 32(4), 2001
- M. J. Fischer, N. A. Lynch, M. S. Paterson, *Impossibility of Distributed Consensus with One Faulty
  Process*, Journal of the ACM 32(2), 1985
- L. Lamport, *The Part-Time Parliament*, ACM TOCS 16(2), 1998
- T. D. Chandra, R. Griesemer, J. Redstone, *Paxos Made Live: An Engineering Perspective*, PODC 2007
- C. Cachin, R. Guerraoui, L. Rodrigues, *Introduction to Reliable and Secure Distributed
  Programming*, Springer, 2011, chapter 5
