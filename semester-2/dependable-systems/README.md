# High-Reliability Systems

> Systemy wysokiej niezawodności (SWN) · semester 2 · 5 ECTS · 30 h lecture, 30 h lab

## What it covers

Keeping a distributed computation correct when parts of it fail: dependability vocabulary, checkpointing and rollback recovery, message logging, consensus and its impossibility results, Byzantine agreement, replication with group communication, failure detectors and self-stabilization. Labs combine HA clusters (Pacemaker, DRBD) with implementing algorithms.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | Dependability concepts | faults, errors, failures; attributes and means; fault trees |
| 02 | Checkpointing and rollback recovery | consistent cuts, the domino effect, coordinated vs independent checkpoints, recovery lines |
| 03 | Message logging | pessimistic, optimistic and causal logging; output commit; garbage collection |
| 04 | Consensus | agreement problems, FLP impossibility, solutions under crash failures |
| 05 | Byzantine agreement | oral and signed messages, the n > 3f bound |
| 06 | Replication and group communication | active vs passive replication, view-synchronous communication |
| 07 | Failure detectors | completeness and accuracy classes, consensus with ◇S |
| 08 | Self-stabilization | Dijkstra's token ring, self-stabilizing graph algorithms |
| 09 | Token loss detection | Misra's algorithm and its extension to non-FIFO channels |
| 10 | High-availability clusters | ClusterIP, Linux Virtual Server, Pacemaker, DRBD |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

Nothing from this course is in the repository yet.

## Related

- [Distributed Databases (RBD), topic 06](../distributed-databases/): atomic commit, 2PC and 3PC, lives there
- [Distributed Algorithms (AROZ)](../../semester-1/distributed-algorithms/): system models and clocks

## Resources

- K. P. Birman, *Guide to Reliable Distributed Systems*, Springer, 2012
- M. Raynal, *Distributed Algorithms for Message-Passing Systems*, Springer, 2013
- E. N. Elnozahy, L. Alvisi, Y.-M. Wang, D. B. Johnson, *A Survey of Rollback-Recovery Protocols in Message-Passing Systems*, ACM Computing Surveys, 2002
- C. Cachin, R. Guerraoui, L. Rodrigues, *Introduction to Reliable and Secure Distributed Programming*, Springer, 2011
- S. van Vugt, *Pro Linux High Availability Clustering*, Apress, 2014

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code SWN.
