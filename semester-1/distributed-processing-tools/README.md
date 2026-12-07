# Distributed Processing Tools

> Narzędzia przetwarzania rozproszonego (NPR) · semester 1 · 5 ECTS · 30 h lecture, 30 h lab

## What it covers

The toolbox for making processes talk: threads and monitors inside one machine, then RPC, distributed objects, message-oriented middleware and tuple spaces between machines, and Ada's tasks and distributed annex as a language that builds these ideas in. The lab project is a distributed monitor on ZeroMQ.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | [POSIX threads and monitors](01-posix-threads-and-monitors/) | mutexes, condition variables, producer-consumer |
| 02 | [Java concurrency](02-java-concurrency/) | synchronized/wait/notify vs java.util.concurrent |
| 03 | [Data serialization](03-data-serialization/) | XDR and Protocol Buffers: describing data independently of the machine |
| 04 | [Remote procedure call](04-remote-procedure-call/) | Sun RPC and gRPC; failure semantics, idempotency, stateless services |
| 05 | [Distributed objects](05-distributed-objects/) | Java RMI: remote interfaces, registry, remote buffer |
| 06 | [ZeroMQ messaging patterns](06-zeromq/) | REQ-REP, PUB-SUB, PUSH-PULL without a broker |
| 07 | [Project: a distributed monitor](07-distributed-monitor/) | mutual exclusion and condition variables across processes over ZeroMQ |
| 08 | [Message-oriented middleware](08-message-oriented-middleware/) | RabbitMQ: queues, exchanges, routing; queuing vs publish-subscribe |
| 09 | Tuple spaces | Linda, associative addressing, JavaSpaces |
| 10 | [Concurrency in Ada](10-ada-concurrency/) | tasks, rendezvous, protected objects; semaphores built from them |
| 11 | Distributed Ada (Annex E) | RCI, remote types and shared passive units |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

- Every lab with code is linked in the table above; the distributed monitor (07) was the semester project.
- There is no code here yet for tuple spaces (09) or Annex E (11).

## Related

- [Safety-Oriented Programming: monitors](../secure-programming/02-monitors-and-read-write-locks/): monitor correctness in C#
- [Internet Technologies (TI)](../internet-technologies/): REST and WebSocket as the web-flavoured version of the same problem

## Resources

- G. Coulouris, J. Dollimore, T. Kindberg, G. Blair, *Distributed Systems: Concepts and Design*
- A. S. Tanenbaum, M. van Steen, *Distributed Systems: Principles and Paradigms*
- E. Freeman, S. Hupfer, K. Arnold, *JavaSpaces Principles, Patterns, and Practice*, Addison-Wesley, 1999
- J. Barnes, *Programming in Ada 2012*, Cambridge University Press, 2014
- P. Hintjens, *ZeroMQ: Messaging for Many Applications* (the zguide, free online)

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code NPR.
