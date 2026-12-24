# Checkpointing and rollback recovery

> Part of [High-Reliability Systems](../) · recovery lines, the domino effect of independent checkpoints, and a Chandy-Lamport snapshot that counts every coin

## Why it matters

A process that crashes loses its state. Saving that state now and then, a **checkpoint**, lets it restart from there
instead of from the beginning. In a distributed system that is not enough: processes have exchanged messages since
their checkpoints, and restoring one of them can leave another remembering a message that, after the rollback, was
never sent. The same problem returns in database recovery, in stream processors that snapshot operator state (Flink
uses a variant of Chandy-Lamport), and in every backup that has to match the rest of a system.

## Core ideas

- **Consistent cut.** A set of states, one per process, is consistent if no message is recorded as received but not
  as sent. Such a message is an **orphan**. A message sent but not yet received is fine: it is in transit, and
  recovery must deliver it again.
- **Recovery line.** After a crash, the system rolls back to the latest consistent cut. Survivors keep their current
  state unless an orphan forces them back to a checkpoint.
- **Domino effect.** With **independent** checkpoints, each process chooses when to save. Rolling one process back can
  orphan a message it sent, which forces its receiver back, which can orphan another message, and so on. In the worst
  case every process ends at its initial state, however many checkpoints it took:

```mermaid
sequenceDiagram
    participant P0
    participant P1
    Note over P0: checkpoint
    P0->>P1: a0
    Note over P1: checkpoint
    P1->>P0: b0
    Note over P0: checkpoint
    P0->>P1: a1
    Note over P1: checkpoint
    P1->>P0: b1
    Note over P1: crash: back to its last checkpoint
```

  P1 forgets sending `b1`, so P0 must forget receiving it and goes back to its last checkpoint, before `a1`. Now P1
  remembers receiving `a1` that was never sent, so it goes back further, and the chain runs to the start.
- **Coordinated checkpoints** avoid the domino effect by making the checkpoints a consistent cut from the start. The
  **Chandy-Lamport** algorithm does it without stopping the system, on FIFO channels: the initiator records its state
  and sends a marker on every outgoing channel; a process that receives its first marker records its state and
  forwards markers; every message that arrives on a channel after the receiver recorded and before that channel's
  marker belongs to the channel's state.
- **What the snapshot is for.** Restoring it means restoring the recorded states and delivering the recorded channel
  messages again. Nothing is lost and nothing is counted twice.

## Hands-on

| File | What it is |
|---|---|
| `recovery.py` | recovery lines over recorded histories, the zigzag pattern, random independent checkpoints, and a bank on FIFO channels with a Chandy-Lamport snapshot and a naive one |
| `test_recovery.py` | the domino effect to the initial state, a coordinated checkpoint stopping it, consistency of every computed recovery line, and the bank total |

```bash
pip install -r requirements.txt
python recovery.py
python -m pytest -q
```

One run on one machine (Python 3.14) printed:

```
Domino effect: two processes checkpoint independently, each just before it sends.
   3 rounds, 12 events: P1 crashes, recovery line [0, 0], 12 events lost
  10 rounds, 40 events: P1 crashes, recovery line [0, 0], 40 events lost

Independent checkpoints, 4 processes, 200 events, P0 crashes (500 random histories):
  checkpoint rate 0.05: events lost median 206, worst 238
  checkpoint rate  0.2: events lost median  30, worst 218
  checkpoint rate  0.5: events lost median   6, worst  81

Global snapshot of a bank holding 400 (4 processes, 1000 runs):
  Chandy-Lamport  wrong total in    0 runs; range 400..400
  naive           wrong total in  985 runs; range 300..430
```

- Checkpointing more often makes the typical rollback short, but the worst case stays large: independent checkpoints
  give no bound.
- The naive snapshot records each balance at its own moment and ignores the channels. A transfer recorded at its
  receiver but not at its sender is counted twice (an orphan); one recorded at its sender but still in a channel is
  not counted at all. Hence totals above and below 400.

## Check yourself

1. Why does the zigzag pattern defeat any number of checkpoints, and which single change to `zigzag()` stops the
   domino effect?
2. Chandy-Lamport assumes FIFO channels. Construct a run with a non-FIFO channel where a transfer overtakes its marker,
   and say what the snapshot gets wrong.
3. Remove the line that adds to `in_transit` in `chandy_lamport`. Which tests fail, and what does the error say about
   the money in flight?
4. The recovery line keeps a survivor's current state when no orphan forces it back. Why is that state usable even
   though it was never saved as a checkpoint?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Builds on [AROZ 03 Data-centric consistency (DSM)](../../../semester-1/distributed-algorithms/): restoring the state of distributed shared memory
- Builds on [AROZ 06 Physical and logical clocks](../../../semester-1/distributed-algorithms/06-physical-and-logical-clocks/): logical time and consistent global states give recovery lines
- Builds on [ZSK 03 Backup and recovery](../../../semester-1/systems-administration/): backup and restore in practice; rollback recovery is the theory
- Feeds into [SRDS 04 Spark and RDDs](../../large-scale-distributed-systems/): checkpointing, compared with Spark's recomputation from lineage
- Feeds into [PSR 03 Disaster recovery](../../../semester-3/distributed-systems-design/): recovery lines and output commit; RPO and RTO in disaster recovery

<!-- connections:end -->

## Further reading

- K. M. Chandy, L. Lamport, *Distributed Snapshots: Determining Global States of Distributed Systems*, ACM TOCS, 1985.
- B. Randell, *System Structure for Software Fault Tolerance*, IEEE TSE, 1975 (the domino effect).
- E. N. Elnozahy, L. Alvisi, Y.-M. Wang, D. B. Johnson, *A Survey of Rollback-Recovery Protocols in Message-Passing
  Systems*, ACM Computing Surveys, 2002.
- P. Carbone et al., *Lightweight Asynchronous Snapshots for Distributed Dataflows*, 2015 (the snapshot in Apache Flink).
