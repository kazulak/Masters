# CRDTs and eventual consistency

> Part of [Safety-Oriented Programming](../) · Replicated data types whose merge is a join, so replicas converge without coordination

## Why it matters

A geo-replicated database, a shopping cart on a phone that goes offline, a shared document edited by
several people at once: each replica accepts writes locally, without waiting for the others, and
exchanges updates later. If two replicas apply concurrent updates and merge them differently, they
diverge for good, or one update silently disappears. Conflict-free replicated data types (CRDTs)
remove the problem by construction: the data type itself guarantees that any two replicas that have
seen the same updates are in the same state. They are used in Riak (counters, sets, maps), Redis
Enterprise active-active databases, and collaborative editors
built on Automerge or Yjs.

## Core ideas

- **Strong eventual consistency (SEC).** Eventual consistency only promises that replicas agree
  *if updates stop*, and lets the application resolve conflicts somehow. SEC adds: replicas that have
  delivered the same set of updates are in the same state, immediately and without a rollback or
  consensus. No conflict is ever reported to the application.
- **State-based CRDTs (CvRDTs).** Replicas send their whole state; the receiver merges. If the states
  form a **join-semilattice**, every update moves the state up, and `merge` is the join (least upper
  bound), then merge is commutative, associative and idempotent. The network may therefore reorder,
  delay and duplicate messages: the result is the join of everything delivered, in any order.
- **Operation-based CRDTs (CmRDTs).** Replicas broadcast operations instead of states. Messages are
  small, but the guarantees move into the network: concurrent operations must commute, and the
  delivery layer must deliver every operation exactly once and, for most types, in causal order.
  The paper shows the two styles can emulate each other.
- **Designing the lattice is the whole job.** A counter whose merge is `max` of one integer loses
  increments; a set where "remove" deletes an element cannot be merged with a replica that has not
  seen the remove. The types here show the standard ways around that:

| Type | State | Merge (join) | Semantics |
|---|---|---|---|
| G-Counter | map replica → own increments | pointwise max | value = sum; each replica owns its entry |
| PN-Counter | two G-Counters P, N | join each | value = P − N |
| LWW-Register | (Lamport time, replica, value) | max by (time, replica) | a later write wins; of concurrent writes, one is kept |
| OR-Set | (element, unique tag) adds + removed tags | union of both | remove deletes the tags it observed; a concurrent add wins |

```mermaid
sequenceDiagram
    participant A as replica a
    participant B as replica b
    Note over A,B: both contain x (tag a1)
    A->>A: remove(x): tombstone a1
    B->>B: add(x): new tag b1
    A->>B: state {adds: x/a1, removed: a1}
    B->>A: state {adds: x/a1, x/b1}
    Note over A,B: merge = union, both see x via b1 (add wins)
```

The price of state-based CRDTs is metadata: the G-Counter has one entry per replica, and the OR-Set
keeps tombstones forever. Real systems compact them (dotted version vectors, causal stability), which
is outside this project.

**Cloud types** (Burckhardt et al.) reach the same goal from the programming-language side. The
programmer declares shared data with cloud types (cloud integers and strings, cloud arrays and entities); each client works on
its own *revision*, and `flush` (or a background sync) forks and joins revisions with the server. A
*revision diagram* shows these forks and joins, and the semantics of a join is defined per type: for
`CInt`, `add` operations are replayed, so concurrent increments add up, like a PN-Counter; `set` is
last-writer-wins, like an LWW-Register. Where a CRDT fixes convergence in the merge function, cloud
types fix it in the join of revisions, and add `flush` as an explicit synchronisation point when a
client needs to see the server's current state before it acts.

## Hands-on

| File | What it is |
|---|---|
| `crdts.py` | G-Counter, PN-Counter, LWW-Register and OR-Set; each docstring states the lattice and why merge is a join |
| `simulation.py` | three replicas gossiping whole states through a network that duplicates, reorders and delays messages |
| `test_crdts.py` | seeded random tests: merge is commutative, associative, idempotent; replicas converge to the expected value |
| `naive.py` | a `max` counter and a "last state wins" set (both converge and lose updates), and a 2P-set that cannot re-add |
| `opbased.py` | an op-based counter: correct with exactly-once delivery, wrong when the network duplicates |
| `test_failures.py` | each broken variant fails in the gossip simulation or a small scenario; the CRDT next to it passes |

Python 3.12+ and pytest:

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

Break it on purpose: change the G-Counter's `max` to `+` and watch idempotence and the counter
simulation fail; make `ORSet.remove` delete the element's pairs from `adds` instead of tombstoning
them, and the law tests fail.

### The laws as QuickCheck properties (Haskell)

The theorem of Shapiro et al. is a statement about laws, not examples: if the states form a
join-semilattice, updates are inflations and merge is the join, then replicas that delivered the
same updates are equal. A property-based test states those laws directly, once, for every type.
`haskell/` has the same four CRDTs behind one class (`merge`, `leq`, `value`, plus `initial` and
`update`) and checks for each of them, as QuickCheck properties: merge is commutative, associative
and idempotent; `leq x y` holds exactly when `merge x y == y`; every update is inflationary; and
every delivery order of the replica states, with duplicates, merges to the same result.

| File | What it is |
|---|---|
| `haskell/src/CRDT.hs` | the `CRDT` class and G-Counter, PN-Counter, LWW-Register, OR-Set |
| `haskell/src/Naive.hs` | `SumCounter` (merge = `+`) and `Incoming` (merge takes the incoming state) |
| `haskell/test/Laws.hs` | the laws, generators of whole histories, and checks that the naive types fail |

States are not generated one by one: QuickCheck generates a *script* of updates and state transfers
over replicas A, B, C, so stamps and tags stay unique, as in the Python tests. When a law fails,
QuickCheck shrinks the script (drops steps, simplifies values) and prints a minimal one. The naive
types are wrapped in `expectFailure`, so the suite passes only if the bug is found. From one run
(GHC 9.10.3, QuickCheck 2.19.0.0):

```text
--- SumCounter: merge is idempotent (expected to fail)
+++ OK, failed as expected. Falsified (after 5 tests and 2 shrinks):
[Do A Inc]
SumCounter 2 /= SumCounter 1
--- Incoming: merge is commutative (expected to fail)
+++ OK, failed as expected. Falsified (after 5 tests and 4 shrinks):
[Do B (Assign 1)]
Incoming 1 /= Incoming 0
```

GHC 9.10 and cabal; from `haskell/`:

```bash
cabal update && cabal test --test-show-details=direct
```

(On Windows, a deep checkout can exceed the path length limit inside `dist-newstyle`; add
`--builddir=C:/tmp/cb` then.)

Compared with the Python tests, QuickCheck adds two things: the properties are generic (written once,
instantiated per type by the type checker), and shrinking turns a random 15-step failure into the one
step that matters. Break `CRDT.hs` the same way as above: with `+` in the G-Counter, idempotence fails
on `[Do A Inc]`; with an OR-Set `remove` that deletes pairs from `adds`, merge is still a union and
only "update is inflationary" fails. What it does not give is a proof: 500 random scripts per law over
three replicas and two elements are evidence, not a theorem for all states. Stating the class laws
in a proof assistant (Coq, Isabelle, Lean) and proving them per type would be the next step.

## Check yourself

1. Why must a G-Counter keep one entry per replica? What goes wrong with a single integer and `max`?
2. The law tests draw three states from one history, not three independent ones. Which assumption of
   the LWW-Register (and of the OR-Set tags) would independent histories break?
3. Under LWW, two concurrent assignments are resolved by replica id. Is that a bug? Who loses, and
   when is that acceptable?
4. The `MaxCounter` and `LastStateSet` both converge. Why is that not enough? Name the lattice each
   one uses and the update it swallows.
5. The op-based counter tolerates reordering but not duplicates. Which operation of an op-based
   OR-Set would also break under reordering, and why does that need causal delivery?
6. Write a remove-wins set: which tags or timestamps would it have to keep?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Builds on [AROZ 04 Client-centric consistency](../../distributed-algorithms/): eventual consistency, made conflict-free by construction
- Feeds into [SRDS 02 NoSQL internals](../../../semester-2/large-scale-distributed-systems/): CRDTs as an alternative to merging divergent versions in the application

<!-- connections:end -->

## Further reading

- M. Shapiro, N. Preguiça, C. Baquero, M. Zawirski, *Conflict-free Replicated Data Types*, SSS 2011
- S. Burckhardt, M. Fähndrich, D. Leijen, B. P. Wood, *Cloud Types for Eventual Consistency*, ECOOP 2012
- M. Shapiro, N. Preguiça, C. Baquero, M. Zawirski, *A Comprehensive Study of Convergent and
  Commutative Replicated Data Types*, INRIA RR-7506, 2011
- M. Kleppmann et al., *A Conflict-Free Replicated JSON Datatype*, IEEE TPDS, 2017
- K. Claessen, J. Hughes, *QuickCheck: A Lightweight Tool for Random Testing of Haskell Programs*,
  ICFP 2000
