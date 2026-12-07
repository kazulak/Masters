# Safety-Oriented Programming

> Metody bezpiecznego programowania (MBP) · semester 1 · 5 ECTS · 30 h lecture, 30 h lab

## What it covers

Writing concurrent and distributed programs that are correct by construction, and finding the bugs when they are not. Each lecture is built around a classic paper: Birrell on threads, Eraser on race detection, Herlihy and Wing on linearizability, the Java memory model, Cilk, CRDTs and Erlang. Labs implement synchronization mechanisms and non-blocking data structures.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | Low-level synchronization | atomicity, conditional synchronization and barriers on modern hardware |
| 02 | [Monitors and read-write locks](02-monitors-and-read-write-locks/) | monitor invariants, wait/notify, fairness, starvation, double-checked locking |
| 03 | Dynamic data-race detection | the Eraser lockset algorithm and its refinements |
| 04 | Static analysis and model checking | high-level data races, false positives and negatives, Java PathFinder |
| 05 | Transactional memory | conditional critical regions, ownership records, atomic commit of a transaction |
| 06 | Linearizability | histories, linearization points, locality, blocking vs non-blocking |
| 07 | Memory models | the Java memory model, happens-before, why sequential consistency is not what you get |
| 08 | [Fork-join parallelism](08-fork-join-parallelism/) | Cilk, computation DAGs, work and span, greedy scheduling |
| 09 | CRDTs and eventual consistency | state- and operation-based CRDTs, cloud types |
| 10 | Actors and message passing | Erlang, supervision and fault tolerance |
| 11 | Safety through types: OCaml | algebraic types, pattern matching, immutability, modules |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

- Two read-write locks in C# (writer preference and a fair variant) with a test driver: [02-monitors-and-read-write-locks](02-monitors-and-read-write-locks/).
- A notebook comparing sequential Fibonacci algorithms, the usual warm-up for fork-join: [08-fork-join-parallelism](08-fork-join-parallelism/).

## Related

- [Distributed Processing Tools: POSIX threads and monitors](../distributed-processing-tools/01-posix-threads-and-monitors/): the same monitor ideas in C
- [Distributed Algorithms (AROZ)](../distributed-algorithms/): consistency models behind CRDTs

## Resources

- A. D. Birrell, *An Introduction to Programming with C# Threads*
- S. Savage et al., *Eraser: A Dynamic Data Race Detector for Multithreaded Programs*, 1997
- M. Herlihy, J. Wing, *Linearizability: A Correctness Condition for Concurrent Objects*, 1990
- J. Manson, W. Pugh, S. Adve, *The Java Memory Model*, 2005
- C. Leiserson, H. Prokop, *A Minicourse on Multithreaded Programming*
- M. Shapiro, N. Preguiça, C. Baquero, M. Zawirski, *Conflict-free Replicated Data Types*, 2011
- J. Armstrong, *Erlang*, Communications of the ACM, 2010

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code MBP.
