# Distributed Algorithms

> Algorytmy rozproszone (AROZ) · semester 1 · 4 ECTS · 30 h lecture, 15 h tutorials

## What it covers

How processes that share no memory and no clock still manage to agree on order, state and resources. The course moves from system models and broadcast primitives through memory consistency models, clocks and mutual exclusion, to load balancing and distributed deadlock detection. Tutorials are pen-and-paper: proving algorithms correct and counting their messages.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | System models and architectures | synchronous vs asynchronous, failure models, classification of distributed systems |
| 02 | Broadcast and group communication | reliable, uniform, FIFO, causal and total-order broadcast; gossip and epidemic protocols; publish-subscribe |
| 03 | Data-centric consistency (DSM) | atomic, sequential, causal and PRAM consistency; protocols that provide them |
| 04 | Client-centric consistency | session guarantees: read-your-writes, monotonic reads and writes, writes-follow-reads |
| 05 | CAP and PACELC | what the CAP theorem actually says, common misreadings, PACELC as the sharper version |
| 06 | Physical and logical clocks | clock synchronization (Cristian, Berkeley, NTP), Lamport clocks, vector clocks |
| 07 | Distributed mutual exclusion | central coordinator, Ricart-Agrawala, token ring, Maekawa; message complexity |
| 08 | Leader election | bully and ring algorithms, election in the presence of failures |
| 09 | Resource management and load balancing | scheduling distributed processes, sender- and receiver-initiated balancing |
| 10 | Distributed deadlock detection | AND, OR and k-out-of-n models; diffusion computations; two-phase detection |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

Nothing from this course is in the repository yet.

## Related

- [Dependable Systems (SWN)](../../semester-2/dependable-systems/): consensus, failure detectors and recovery build on these models
- [Distributed Databases (RBD)](../../semester-2/distributed-databases/): replication and vector clocks from the database side

## Resources

- A. S. Tanenbaum, M. van Steen, *Distributed Systems: Principles and Paradigms* (free 4th edition at distributed-systems.net)
- N. A. Lynch, *Distributed Algorithms*, Morgan Kaufmann, 1996
- A. D. Kshemkalyani, M. Singhal, *Distributed Computing: Principles, Algorithms, and Systems*, Cambridge University Press, 2008
- G. Tel, *Introduction to Distributed Algorithms*, Cambridge University Press
- J. Brzeziński, *Ocena stanu globalnego w systemach rozproszonych*, OWN, 2001

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code AROZ.
