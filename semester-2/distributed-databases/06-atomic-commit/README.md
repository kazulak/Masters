# Atomic commit: 2PC and 3PC

> Part of [Distributed Databases](../) · why two-phase commit blocks, how three-phase commit avoids it, and what that costs

## Why it matters

A distributed transaction writes at several sites, and either all of them commit or none do. Two-phase
commit (2PC) is how XA transactions, PostgreSQL `PREPARE TRANSACTION`, and Spanner's cross-shard writes
do it. Its weak spot is the coordinator: if it fails at the wrong moment, prepared participants hold
their locks and wait. Three-phase commit (3PC) removes that wait, but only under assumptions that real
networks break.

## Core ideas

**2PC.** Phase 1: the coordinator asks for votes; a participant that votes yes enters READY and has
given up the right to abort on its own. Phase 2: the coordinator decides (commit only if every vote was
yes) and tells everyone.

```mermaid
stateDiagram-v2
    direction LR
    state "Coordinator" as C {
        [*] --> WAIT: send prepare
        WAIT --> COMMIT: all yes
        WAIT --> ABORT: a no or timeout
    }
    state "Participant" as P {
        [*] --> READY: vote yes
        [*] --> P_ABORT: vote no
        READY --> P_COMMIT: commit msg
        READY --> P_ABORT: abort msg
    }
```

READY is adjacent to both COMMIT and ABORT. If the coordinator crashes after collecting yes votes and
before anyone hears the decision, a READY participant cannot tell which one the coordinator chose. The
**cooperative termination protocol** has it ask the other participants: if one of them has the decision,
or voted no (so the outcome is abort), everyone can finish. If all of them are READY, nobody knows, and
any guess might contradict the coordinator's log. They **block** until it recovers.

**Write-ahead log records**, each forced to disk *before* the next message is sent:

| Site | Record | Why it is forced |
|---|---|---|
| coordinator | `begin_commit` | after a restart it knows which transaction and participants to finish |
| participant | `ready` | the yes vote is a promise; after a crash it must still keep it and ask for the outcome |
| participant | `abort` (no vote) | it may abort locally at once and forget the transaction |
| coordinator | `commit` / `abort` | so that every participant asking after a restart gets the same answer |
| participant | `commit` / `abort` | so the outcome survives a crash before the changes reach the data files |

**3PC** (Skeen, 1981) adds a PRECOMMIT state between READY and COMMIT. The coordinator sends commit only
after every participant has acknowledged pre-commit. Now no state is adjacent to both COMMIT and ABORT:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> READY: vote yes
    [*] --> ABORT: vote no
    READY --> PRECOMMIT: prepare-to-commit
    READY --> ABORT: abort msg, or timeout
    PRECOMMIT --> COMMIT: commit msg, or timeout
```

When the coordinator times out, the survivors elect a new one, which applies the termination rule: if
anyone committed or aborted, follow it; if anyone is PRECOMMIT, all voted yes, so bring everyone to
PRECOMMIT and commit; if everyone is READY, nobody can have committed, so abort. No case waits.

That last step, "everyone *I can hear* is READY, so nobody committed", is true only if the sites it
cannot hear have crashed. Under a **network partition** the coordinator's side (which has pre-committed)
commits while the other side (all READY) aborts. 3PC trades blocking for a split decision.

| Assumption | 2PC | 3PC |
|---|---|---|
| Sites fail by crashing (no lies) | needed | needed |
| Synchronous: timeout means crashed | not needed | needed |
| No network partitions | not needed: the cut side blocks | needed: otherwise atomicity breaks |
| Blocks if the coordinator fails | yes, if all survivors are READY | no |
| Message rounds on the happy path | 2 | 3 |

Neither is what large systems run. Non-blocking commit is a consensus problem, and consensus works with
partitions as long as a majority can talk. **Paxos Commit** (Gray and Lamport) and Spanner keep 2PC but
replicate the coordinator's state (and each participant's) with Paxos, so "the coordinator crashed" stops
being a single point of failure.

## Hands-on

| Path | What it is |
|---|---|
| `commit.py` | both protocols as straight-line scripts with a crash point or a partition; `SCENARIOS` lists the cases |
| `test_commit.py` | asserts each scenario's decision per site, blocked or not, atomic or not, and the log records |
| `tla/` | 2PC in TLA+, checked by TLC over every interleaving of 3 RMs (see below) |

```bash
cd semester-2/distributed-databases/06-atomic-commit
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python commit.py     # prints every scenario: final state and log of each site
pytest -q
```

`crash_after=k` crashes the coordinator after its phase-2 message reaches the first `k` participants;
`cut={...}` partitions those participants away right after the votes. Excerpt of `python commit.py`:

```
== 2PC crash, nobody told: blocked=True atomic=True
  C   COMMIT (crashed)     log: begin_commit, commit
  P1  READY                log: ready
== 3PC partition: blocked=False atomic=False
  C   COMMIT               log: begin_commit, precommit, commit
  P1  COMMIT               log: ready, precommit, commit
  P2  ABORT                log: ready, abort
```

### 2PC in TLA+ (`tla/`)

The Python scripts run the cases someone thought of: ten scenarios, each one fixed sequence of
messages. `tla/TwoPC.tla` describes 2PC as a set of actions (an RM prepares or votes no, the TM
collects votes, decides, sends, crashes; an RM receives the decision or copies a peer that has decided)
and TLC, the TLA+ model checker, explores **every interleaving** of those actions for 3 RMs. Messages
are a set that only grows, so delay, reordering and duplicates come for free. The price: the result
holds only for this bounded model (3 RMs, one transaction, TM never recovers), and the spec is an
abstraction you must trust, not the code that runs.

| File | What it is |
|---|---|
| `TwoPC.tla` | the protocol, with constants `Broken` (TM commits on a majority of votes) and `TMMayCrash` |
| `AtomicCommit.tla` | atomic commit with no protocol: commit only if all voted, abort only if nobody committed |
| `TwoPC.cfg` | correct 2PC: `TypeOK`, `Consistent`, refinement of `AtomicCommit`, and "every prepared RM eventually decides" |
| `TwoPCBroken.cfg` | majority commit: TLC must find a `Consistent` violation |
| `TwoPCCrash.cfg` | TM may crash: still consistent, but TLC must find a prepared RM that never decides |
| `check.sh` | runs TLC on the three models and exits 0 only if each ends as described |

```bash
cd semester-2/distributed-databases/06-atomic-commit/tla
curl -fLO https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar  # git-ignored
sh check.sh        # Java 11+; or TLA2TOOLS=/path/to/tla2tools.jar sh check.sh
```

One run on one machine (TLC 1.8.0, Java 24), about 2 s per model:

```
ok   TwoPC: No error has been found (461 distinct states found)
ok   TwoPCBroken: Invariant Consistent is violated (432 distinct states found)
ok   TwoPCCrash: Temporal property EveryPreparedRMDecides was violated (922 distinct states found)
```

`TwoPC` covers the whole reachable state space; `TwoPCBroken` stops at the first violation. The
broken counterexample, trimmed to the variables that change (`java -cp tla2tools.jar tlc2.TLC -config
TwoPCBroken.cfg TwoPC.tla`):

```
State 5: <TMRcvPrepared(r2)>  rmState = (r1 :> "prepared" @@ r2 :> "prepared" @@ r3 :> "working")
                              tmPrepared = {r1, r2}
State 6: <TMCommit>           tmState = "committed"
State 7: <TMSendDecision>     msgs = {[type |-> "Commit"], ...}
State 8: <RMRcvDecision(r1)>  rmState = (r1 :> "committed" @@ r2 :> "prepared" @@ r3 :> "working")
State 9: <RMChooseToAbort(r3)> rmState = (r1 :> "committed" @@ r2 :> "prepared" @@ r3 :> "aborted")
```

Two of three votes are a majority, so the TM commits (state 6) while r3 has not voted. r3 still has the
right to vote no and uses it (state 9), and r1 has already committed. A yes vote is a promise; the
absence of a vote is not, so "all" cannot be weakened to "most".

With `TMMayCrash`, `Consistent` and the refinement still hold in all 922 states: a crash never makes
2PC unsafe. The liveness property fails instead, under weak fairness (any step that stays possible is
eventually taken):

```
State 2: <RMPrepare(r2)>   State 3: <TMCrash>   State 4: <RMPrepare(r1)>
State 5: <RMPrepare(r3)>   rmState = (r1 :> "prepared" @@ r2 :> "prepared" @@ r3 :> "prepared")
                           tmUp = FALSE, msgs = three Prepared messages, no decision
State 6: Stuttering
```

No step is possible: the TM is down, and `RMAskPeer` needs a peer that has decided. This is the Python
scenario "2PC crash, nobody told". The RMs cannot abort on their own, because the state where the TM
*had* logged commit before crashing looks the same to them (same `rmState`, same `msgs`). TLC confirms
it is reachable, as a demonstration with an invariant it must break:

```bash
java -cp tla2tools.jar tlc2.TLC -config TwoPCCrash.cfg -inv \
  '~(tmState = "committed" /\ ~tmUp /\ msgs = {[type |-> "Prepared", rm |-> r] : r \in RM})' TwoPC.tla
```

3PC (`three_phase_commit` in `commit.py`) escapes exactly this state: with PRECOMMIT in between, "all
READY" proves nobody committed, so the survivors may abort. That proof needs timeouts to mean crashes,
which the Python partition scenario shows is not always true.

## Check yourself

1. In "2PC crash, nobody told" the coordinator's log already says `commit`. Why may the participants
   still not commit on their own, even though commit would turn out to be right here?
2. Why must a participant force `ready` *before* sending its yes vote? Describe the crash that breaks
   atomicity if it sends first and logs afterwards.
3. In 3PC, why must the coordinator wait for *all* pre-commit acknowledgements before sending commit?
   Change `three_phase_commit` to commit after the first acknowledgement and find a crash scenario
   that the termination rule then gets wrong.
4. In the 3PC partition, which side made the "wrong" decision? Would a rule "only a majority may
   decide" fix it, and what would it cost the minority side?
5. Add recovery: a crashed coordinator restarts and reads its log. What should it do after
   `begin_commit` only, after `precommit`, and after `commit`, in each protocol?
6. In `tla/TwoPC.tla`, add the tempting rule "if the TM is down and every RM is prepared, an RM may
   abort". Which model breaks? Why does TLC's counterexample need a `Commit` message already sent?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Feeds into [SWN 04 Consensus](../../dependable-systems/04-consensus/): 2PC blocks when the coordinator fails; non-blocking commit is an agreement problem

<!-- connections:end -->

## Further reading

- D. Skeen, *Nonblocking Commit Protocols*, SIGMOD 1981
- J. Gray, L. Lamport, *Consensus on Transaction Commit*, ACM TODS 31(1), 2006 (Paxos Commit)
- L. Lamport, *Specifying Systems*, Addison-Wesley, 2002 (TLA+ and TLC)
- J. C. Corbett et al., *Spanner: Google's Globally-Distributed Database*, OSDI 2012
- P. A. Bernstein, V. Hadzilacos, N. Goodman, *Concurrency Control and Recovery in Database Systems*,
  Addison-Wesley, 1987, chapter 7
- M. T. Özsu, P. Valduriez, *Principles of Distributed Database Systems*, 4th ed., chapter on distributed
  reliability
