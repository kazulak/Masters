# Core ideas

Fourteen courses list well over a hundred topics. Underneath them sit about a dozen ideas that come back in course
after course, each time at a larger scale. This page names them, says what is worth really understanding, and
points to code in this repository where you can watch each idea work and break.

It is a curated reading of the syllabus cards and the topic notes, written with AI assistance, not the official
syllabus. The [programme map](MAP.md) shows every topic link; this page says which of them matter most and why.

Each idea has the same parts: what it says, the classic mistake, where to see it run, the primary source, and two
questions to check yourself.

## 1. What is possible depends on the failure model

A distributed algorithm is only correct relative to its assumptions: which components fail, how (crash, omission,
Byzantine), and whether message delays are bounded. With no bound on delay, a slow process and a crashed one look the
same, and FLP shows that no deterministic algorithm can then guarantee consensus with even one crash. Practical
protocols keep safety always and need timing only for progress.

- **Classic mistake:** treating a timeout as proof of a crash. It is a guess, and protocols must stay safe when it is wrong.
- **See it:** [SWN 04](semester-2/dependable-systems/04-consensus/) (Paxos stays safe with any message delay and loss),
  [PSIEC 07](semester-1/network-programming/07-sctp/) (SCTP heartbeats: a timeout-based failure detector).
- **Courses:** AROZ 01, SWN 01, SWN 04, SWN 05, SWN 07.
- **Read:** Fischer, Lynch, Paterson, *Impossibility of Distributed Consensus with One Faulty Process*, 1985;
  Chandra, Toueg, *Unreliable Failure Detectors for Reliable Distributed Systems*, 1996.
- **Check yourself:** What does Paxos give up when the network is asynchronous, safety or liveness? Why does Byzantine
  agreement need n > 3f processes while crash consensus needs only n > 2f?

## 2. Order comes from causality, not from clocks

Machines do not share a clock, and synchronized clocks still drift. What can be known is causality: an event happened
before another if a chain of process steps and messages leads from one to the other. Lamport clocks respect that order;
vector clocks capture it exactly and so can tell when two events are concurrent. The same relation defines what a
thread may see in a memory model and when two memory accesses race.

- **Classic mistake:** resolving conflicts by wall-clock timestamps from different machines. Last-writer-wins by clock
  silently drops updates when clocks disagree.
- **See it:** [AROZ 06](semester-1/distributed-algorithms/06-physical-and-logical-clocks/) (Lamport and vector clocks),
  [MBP 03](semester-1/secure-programming/03-dynamic-race-detection/) (happens-before race detection, ThreadSanitizer).
- **Courses:** AROZ 06, MBP 03, MBP 07, RBD 08, SRDS 02, PSR 05.
- **Read:** Lamport, *Time, Clocks, and the Ordering of Events in a Distributed System*, 1978.
- **Check yourself:** Why can a Lamport clock not detect concurrency, while a vector clock can? Why does a happens-before
  race detector miss some races that a lockset detector reports?

## 3. Consistency models are contracts

"Consistent" means nothing until you say which model. Linearizability makes a replicated or concurrent object behave
like one copy acting at one instant. Sequential consistency drops real time; causal consistency keeps only cause and
effect; eventual consistency promises only that replicas converge. Stronger models need coordination, and coordination
costs latency always and availability during a partition.

- **Classic mistake:** reading CAP as "pick two of three". A partition is not a choice; the choice is what to give up
  while one lasts, and PACELC adds the latency cost when there is none.
- **See it:** [MBP 06](semester-1/secure-programming/06-linearizability/) (a linearizability checker that rejects a
  broken queue), [MBP 09](semester-1/secure-programming/09-crdts-and-eventual-consistency/) (replicas that converge).
- **Courses:** AROZ 03, AROZ 04, AROZ 05, MBP 06, RBD 07, RBD 08, SRDS 03.
- **Read:** Herlihy, Wing, *Linearizability: A Correctness Condition for Concurrent Objects*, 1990;
  Abadi, *Consistency Tradeoffs in Modern Distributed Database System Design*, 2012.
- **Check yourself:** Give a history that is sequentially consistent but not linearizable. Which Cassandra consistency
  levels make reads see the latest acknowledged write, and what does that cost?

## 4. Shared memory is not what the source code says

`counter++` is a load, an add and a store, and two threads can interleave them. Compilers and processors also reorder
memory operations that look independent, so a flag set after the data can be seen before it. A program is correct only
through the guarantees of its memory model: data-race-free programs behave sequentially consistently, and every other
program gets far weaker promises.

- **Classic mistake:** publishing data through a plain flag, or double-checked locking without a release/acquire pair.
  It works in tests on x86 and fails elsewhere.
- **See it:** [MBP 01](semester-1/secure-programming/01-low-level-synchronization/) (lost updates in C, and in Python
  with and without the GIL), [MBP 07](semester-1/secure-programming/07-memory-models/) (litmus tests showing real
  reorderings).
- **Courses:** MBP 01, MBP 07, NPR 02.
- **Read:** Manson, Pugh, Adve, *The Java Memory Model*, 2005; Boehm, *Threads Cannot Be Implemented as a Library*, 2005.
- **Check yourself:** Which outcome of the store-buffering test is impossible under sequential consistency, and why does
  x86 allow it? What do release and acquire promise that relaxed atomics do not?

## 5. Synchronization: invariants first, then progress

A lock or monitor protects an invariant: the condition that holds whenever nobody is inside. Waiting is correct only
when the waiter re-checks its condition after waking, and the design is finished only when progress is argued too:
no deadlock, no starvation, fairness where it matters. Non-blocking structures replace locks with compare-and-swap and
a linearization point, which brings its own problems: ABA and safe memory reclamation.

- **Classic mistakes:** `if` instead of `while` around a wait; waking one waiter when the wrong kind may be woken;
  acquiring two locks in different orders; assuming CAS alone makes a structure safe when nodes are reused.
- **See it:** [MBP 02](semester-1/secure-programming/02-monitors-and-read-write-locks/) (a read-write lock that hung
  with `Pulse`, and its test), [MBP 06](semester-1/secure-programming/06-linearizability/) (ABA in C, fixed with tags;
  epochs in Rust), [AROZ 07](semester-1/distributed-algorithms/07-distributed-mutual-exclusion/) (mutual exclusion
  over messages).
- **Courses:** MBP 01, MBP 02, MBP 05, MBP 06, NPR 01, NPR 10, AROZ 07, AROZ 10, RBD 05.
- **Read:** Hoare, *Monitors: An Operating System Structuring Concept*, 1974; Herlihy, *Wait-Free Synchronization*, 1991.
- **Check yourself:** Why does a ticket lock prevent starvation while test-and-set does not? Why can a garbage
  collector hide the ABA problem?

## 6. Agreement is the core of fault tolerance

Replicating a service only helps if the replicas agree on what happened. Consensus lets a group decide one value
despite crashes, and repeated consensus gives a replicated log: state machine replication. Atomic commit is agreement
on one bit where every participant can veto, and two-phase commit blocks if the coordinator fails at the wrong moment.
Systems such as etcd, ZooKeeper and Spanner are consensus put to work.

- **Classic mistake:** calling two-phase commit fault-tolerant. It is atomic, not live: a crashed coordinator can leave
  prepared participants waiting with locks held.
- **See it:** [SWN 04](semester-2/dependable-systems/04-consensus/) (Paxos in Python, and checked exhaustively in TLA+),
  [RBD 06](semester-2/distributed-databases/06-atomic-commit/) (2PC and 3PC, and TLC finding the blocking state).
- **Courses:** SWN 04, SWN 05, SWN 06, RBD 06, RBD 07, ZSR 08.
- **Read:** Lamport, *Paxos Made Simple*, 2001; Gray, Lamport, *Consensus on Transaction Commit*, 2006;
  Ongaro, Ousterhout, *In Search of an Understandable Consensus Algorithm (Raft)*, 2014.
- **Check yourself:** Why must any two Paxos quorums intersect, and what goes wrong if a proposer ignores the values
  reported in phase 1? What extra assumption lets 3PC avoid blocking, and why does it fail under partitions?

## 7. Replicate, then reconcile

When replicas accept writes independently, they diverge, and something must merge them. Conflict-free replicated data
types make merging automatic by design: if merge is commutative, associative and idempotent, replicas that saw the same
updates converge whatever the order and however often messages repeat. Dynamo-style stores add quorums (N, R, W) and
vector clocks to decide which versions are concurrent.

- **Classic mistake:** a merge that is not idempotent, such as adding two counter values. Every retry or duplicated
  message then corrupts the state.
- **See it:** [MBP 09](semester-1/secure-programming/09-crdts-and-eventual-consistency/) (CRDTs in Python, and their
  merge laws as QuickCheck properties that catch the naive merge).
- **Courses:** MBP 09, AROZ 04, RBD 08, SRDS 02, SRDS 03.
- **Read:** Shapiro, Preguiça, Baquero, Zawirski, *Conflict-free Replicated Data Types*, 2011;
  DeCandia et al., *Dynamo: Amazon's Highly Available Key-value Store*, 2007.
- **Check yourself:** Why does a G-Counter keep one entry per replica instead of a single number? With N = 3, which
  choices of R and W guarantee that a read overlaps the latest write?

## 8. Every remote call can fail halfway

A request that times out may have been executed or not, and the caller cannot tell. So remote calls have failure
semantics: at-most-once, at-least-once, or exactly-once effects built from at-least-once delivery plus idempotent
processing. Idempotency keys, deduplication and stateless services are how real systems make retries safe.

- **Classic mistake:** retrying a non-idempotent operation, such as a transfer or an append, and applying it twice.
- **See it:** [NPR failure-semantics project](semester-1/distributed-processing-tools/projects/failure-semantics/)
  (the same RPC under message loss with each semantics),
  [TI 05](semester-1/internet-technologies/05-rest-and-resource-oriented-design/) (an `Idempotency-Key` on bulk updates).
- **Courses:** NPR 04, NPR 08, TI 05, SRDS 06, PSR 01, PSR 06.
- **Read:** Birrell, Nelson, *Implementing Remote Procedure Calls*, 1984; Helland, *Idempotence Is Not a Medical
  Condition*, 2012.
- **Check yourself:** Why can no protocol give exactly-once delivery over a lossy network, and what do systems offer
  instead? Which HTTP methods are idempotent by definition?

## 9. Keep a log you can replay

Recovery means rebuilding state after a failure. Checkpoints save state; message logs record what happened since, so a
process can be replayed to where it was. A checkpoint is useful only as part of a consistent cut, one with no message
received but not sent. The same idea, the log as the source of truth, reappears as write-ahead logs, Kafka topics,
Spark lineage and event sourcing.

- **Classic mistake:** independent checkpoints that do not form a consistent cut, so rollback cascades (the domino
  effect); in operations, backups that were never restored, so the RPO and RTO are guesses.
- **See it:** [SWN 02](semester-2/dependable-systems/02-checkpointing-and-rollback-recovery/) (the domino effect,
  and a Chandy-Lamport snapshot that counts every coin), [SWN 03](semester-2/dependable-systems/03-message-logging/)
  (a server rebuilt by replaying its log; output commit).
- **Courses:** SWN 02, SWN 03, SRDS 04, SRDS 06, ZSK 03, PSR 03.
- **Read:** Chandy, Lamport, *Distributed Snapshots: Determining Global States of Distributed Systems*, 1985;
  Elnozahy et al., *A Survey of Rollback-Recovery Protocols in Message-Passing Systems*, 2002.
- **Check yourself:** Why must a snapshot algorithm record messages in transit? What does pessimistic logging cost on
  every message, and what does it save at recovery?

## 10. Scale by dividing work, and count the coordination

Parallel speed-up is bounded by the work that cannot be divided. In fork-join terms, a computation has work T1 and span
T∞, and no number of processors beats T1/T∞. Data scales the same way: partitioning spreads load only if the keys
spread evenly, and every operation that crosses partitions pays for coordination. Consistent hashing, work stealing and
locality-aware scheduling are the tools.

- **Classic mistake:** adding threads or nodes to a computation that is bound by its span or by one hot partition.
- **See it:** [MBP 08](semester-1/secure-programming/08-fork-join-parallelism/) (fork-join in Java, Go and OpenCilk,
  with work and span measured).
- **Courses:** MBP 08, RBD 02, RBD 03, SRDS 02, SRDS 04, SRDS 07, KSCH 05.
- **Read:** Blumofe, Leiserson, *Scheduling Multithreaded Computations by Work Stealing*, 1999;
  Karger et al., *Consistent Hashing and Random Trees*, 1997; Dean, Ghemawat, *MapReduce*, 2004.
- **Check yourself:** What does a greedy scheduler guarantee about running time on P processors? Why does consistent
  hashing move only a fraction of the keys when a node joins?

## 11. One run passes; check every run

A concurrent or distributed program can pass its tests and still be wrong, because the tests saw one schedule. Tools
differ in how many schedules they cover: a race detector checks the run it observes, property-based testing tries many
random inputs and shrinks failures, and a model checker explores every interleaving of a bounded model. Types rule out
whole classes of errors before the program runs.

- **Classic mistake:** "the stress test passed a thousand times". A rare interleaving may need a different machine,
  load or compiler to appear.
- **See it:** [MBP 03](semester-1/secure-programming/03-dynamic-race-detection/) (Eraser and ThreadSanitizer),
  [MBP 04](semester-1/secure-programming/04-static-analysis-and-model-checking/) (a model checker, and loom on real
  Rust code), [SWN 04](semester-2/dependable-systems/04-consensus/) and
  [RBD 06](semester-2/distributed-databases/06-atomic-commit/) (TLA+), [MBP 11](semester-1/secure-programming/11-safety-through-types-ocaml/) (types).
- **Courses:** MBP 03, MBP 04, MBP 09, MBP 11, SWN 04, RBD 06.
- **Read:** Savage et al., *Eraser: A Dynamic Data Race Detector for Multithreaded Programs*, 1997;
  Newcombe et al., *How Amazon Web Services Uses Formal Methods*, 2015.
- **Check yourself:** What does a model checker prove, and about which model? Why does loom find the relaxed
  message-passing bug that a sequentially consistent model checker cannot?

## 12. Isolation and least privilege

Security rests on few principles: give each component only the rights it needs, separate what must not affect each
other, and authenticate every party at each trust boundary. Namespaces, cgroups, sandboxes and VPNs are isolation
mechanisms; Kerberos and mutual TLS are authentication across a network. Security management then treats what remains
as risk: identified, valued and reduced by chosen controls.

- **Classic mistakes:** trusting everything inside the perimeter; treating a container as a security boundary by
  default; storing passwords in a form that can be read back.
- **See it:** [PSR 08](semester-3/distributed-systems-design/08-project-book-ai-library/) (passwords stored as salted
  scrypt hashes, with a test).
- **Courses:** BSR 01, BSR 02, BSR 04, BSR 05, KSCH 02, ZBIT 03.
- **Read:** Saltzer, Schroeder, *The Protection of Information in Computer Systems*, 1975.
- **Check yourself:** Which Linux namespaces does a container get, and what do they not isolate? Why does a salted, slow
  hash protect stored passwords better than a fast one?

## 13. Systems are operated, not only built

A deployed system needs to be observed, changed and repaired. Metrics, logs and traces show what it is doing; health
checks and restart policies repair common failures automatically; declarative configuration and immutable
infrastructure make change repeatable and reviewable. Let-it-crash supervision in Erlang and restart policies in
Kubernetes are the same idea.

- **Classic mistakes:** hand-configured servers nobody can rebuild; alerting on causes instead of on what users see;
  health checks that report healthy while the service cannot do its job.
- **See it:** [MBP 10](semester-1/secure-programming/10-actors-and-message-passing/) (a supervisor restarting a
  crashed process), [PSR 08](semester-3/distributed-systems-design/08-project-book-ai-library/) (a microservice
  project with CI).
- **Courses:** MBP 10, ZSR 04, ZSR 05, ZSR 06, ZSR 08, PSR 02, PSR 05, PSR 07.
- **Read:** Armstrong, *Making Reliable Distributed Systems in the Presence of Software Errors*, 2003;
  Beyer et al., *Site Reliability Engineering*, 2016, chapter 6.
- **Check yourself:** What is the difference between a liveness and a readiness probe? Why does a supervisor restart a
  failed process instead of handling the error where it occurred?
