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

### Exhaustive check with TLA+ (`tla/`)

The random scheduler samples a few thousand schedules. `tla/Paxos.tla` is the same protocol as a
TLA+ specification, and the TLC model checker explores **every** interleaving of a small model:
3 acceptors, 2 values, ballots 1..3. The network is a set of messages that only grows, so any
message can be received late, twice, or never (delay, reordering, duplication and loss in one rule).

| TLA+ (`Paxos.tla`) | `paxos.py` |
|---|---|
| `promised`, `accepted`, `msgs` | `Acceptor.promised`, `Acceptor.accepted`, `Paxos.net` |
| `Prepare(b)` (phase 1a) | `Paxos.start`, `Proposer.new_ballot` |
| `Promise(a)` (phase 1b) | `Paxos.deliver`, kind `"prepare"` |
| `Accept(b, v)` (phase 2a), `SafeValue` | `Proposer.on_promise` (`max(reported)[1]`) |
| `Accepted(a)` (phase 2b) | `Paxos.deliver`, kind `"accept"` |
| `Chosen`, `Agreement` | `Paxos.chosen`, `Paxos.safe` |
| `IgnoreAccepted = TRUE` (`PaxosBroken.cfg`) | `ignore_accepted=True` |

Proposers have no variables: each ballot has one owner, so its state is read off the messages.
Crashes need no action because acceptor state is on stable storage; `forget_on_recover` and the
learners are not modelled. `check.sh` needs Java 11+ and the pinned TLC jar (v1.8.0; v1.7.4 lacks
`-noGenerateSpecTE`), which is not committed:

```bash
curl -sSLo tla/tla2tools.jar https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar
sh tla/check.sh        # or TLA2TOOLS=/path/to/tla2tools.jar sh tla/check.sh
```

It passes only if correct Paxos satisfies `TypeOK` and `Agreement` in every reachable state and the
broken proposer violates `Agreement`. Deadlock checking is off (`-deadlock`): a run where nothing
is left to do is a normal end. One run on one machine (16 cores, TLC 1.8.0, Java 24):

```
3138006 states generated, 321471 distinct states found, 0 states left on queue.
Finished in 18s
OK: Agreement holds in every reachable state
```

`SYMMETRY` lets TLC check one state per renaming of acceptors and values; without it the same model
has 3,753,729 distinct states (49 s). The broken model fails after 6,618 distinct states. TLC's
trace, abridged to the action of each step and the variable that matters (`msgs` omitted):

```
Error: Invariant Agreement is violated.
State 2: <Prepare(1) ...>
State 3: <Prepare(2) ...>
State 4: <Promise(a1) ...>
State 5: <Promise(a1) ...>
State 6: <Promise(a2) ...>
State 7: <Accept(1,v0) ...>
State 8: <Accepted(a2) ...>   accepted = (a1 :> None @@ a2 :> [ballot |-> 1, value |-> v0] @@ a3 :> None)
State 9: <Promise(a2) ...>    msgs \ni [ballot |-> 2, kind |-> "promise", src |-> a2,
                                        accepted |-> [ballot |-> 1, value |-> v0]]
State 10: <Accept(2,v1) ...>
State 11: <Accepted(a1) ...>
State 12: <Accepted(a2) ...>  accepted = (a1 :> [ballot |-> 2, value |-> v1] @@ a2 :> [ballot |-> 2, value |-> v1] @@ a3 :> None)
State 13: <Accepted(a3) ...>  accepted = (... @@ a3 :> [ballot |-> 1, value |-> v0])
```

- States 2-7: ballots 1 and 2 both get promises from {a1, a2}; ballot 1 sends `accept(1, v0)`.
- State 8: a2 votes for (1, v0). State 9: a2 then promises ballot 2 and reports that vote.
- State 10: ballot 2 has promises from {a1, a2}, one reporting v0; the broken proposer sends v1.
- States 11-12: a1 and a2 accept (2, v1), so v1 is chosen.
- State 13: the old `accept(1, v0)` reaches a3, which promised only ballot 1: v0 is chosen by
  {a2, a3}. Correct Paxos sends v0 in state 10, and then the late vote is harmless.

What TLC proves here and the random schedules cannot: no interleaving of this bounded model, however
unlikely, chooses two values. What it does not prove: anything about 4 ballots or 5 acceptors (the
model is finite; a proof needs TLAPS or a hand proof), and nothing about liveness. Termination would
need fairness assumptions and a stable leader, and by FLP fails on some admissible schedule anyway;
`Spec` has no fairness and no liveness property is checked.

## Check yourself

1. In the trace above, which acceptor lies in both majorities, and what should P1 have proposed?
2. Why must an acceptor also report its accepted value, and not only promise? Make `promise` carry
   `None` always and see whether the search finds a violation.
3. Change the majority to `n_acceptors // 2` (so two "majorities" need not intersect). How quickly
   does the search find two decisions?
4. The duel is fair: every message is delivered. Which FLP assumption does it rely on, and what extra
   assumption would let a leader-based Paxos terminate?
5. Why is it safe for an acceptor to answer a duplicated `prepare(n)` again with the same promise?
6. The TLC trace uses only ballots 1 and 2. Set `MaxBallot = 2` in both `.cfg` files and rerun
   `check.sh`: how many distinct states remain, and what kind of bug could a 2-ballot model miss?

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
- L. Lamport, *Specifying Systems: The TLA+ Language and Tools for Hardware and Software
  Engineers*, Addison-Wesley, 2002
- The TLA+ Examples repository, github.com/tlaplus/Examples (includes Lamport's own Paxos specs)
