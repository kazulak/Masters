# Distributed Databases

> Rozproszone bazy danych (RBD) · semester 2 · 4 ECTS · 30 h lecture, 30 h lab

## What it covers

How one logical database is split across sites and still answers queries and runs transactions correctly: fragmentation and allocation, distributed query optimization, concurrency control, atomic commit, and replication from 1-copy serializability to multi-master with conflicts. Labs used PostgreSQL, Oracle, Cassandra and MongoDB.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | Architectures | distributed, multi-database and parallel database systems |
| 02 | Fragmentation | horizontal (primary and derived), vertical (bond energy algorithm), sharding |
| 03 | Data allocation | the allocation problem and its heuristics |
| 04 | Distributed query processing | localization, semi-joins, SDD-1 |
| 05 | Distributed concurrency control | global serializability, distributed locking, timestamp ordering, distributed deadlock |
| 06 | Atomic commit: 2PC and 3PC | why 2PC blocks, how 3PC avoids it and what it assumes |
| 07 | Replication | synchronous vs asynchronous, 1-copy serializability, Thomas' write rule |
| 08 | Multi-master replication and conflicts | eventual and causal consistency, snapshot isolation, vector clocks, conflict resolution |
| 09 | Distributed NoSQL | the BASE model; Cassandra and MongoDB in practice |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

Nothing from this course is in the repository yet.

## Related

- [High-Reliability Systems (SWN)](../dependable-systems/): non-blocking 3PC and consensus
- [Large Scale Distributed Systems (SRDS)](../large-scale-distributed-systems/): Dynamo, BigTable and Cassandra internals
- [Distributed Algorithms (AROZ)](../../semester-1/distributed-algorithms/): clocks and consistency models

## Resources

- M. T. Özsu, P. Valduriez, *Principles of Distributed Database Systems*, Springer (4th ed., 2020)
- P. A. Bernstein, E. Newcomer, *Principles of Transaction Processing*, 2nd ed., Morgan Kaufmann, 2009
- M. Kleppmann, *Designing Data-Intensive Applications*, O'Reilly, 2017

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code RBD.
