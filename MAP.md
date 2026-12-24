# Programme map

This map shows how the 14 technical courses connect, topic by topic: what each course provides to the others.
The links come from the syllabus cards. The tables and graphs are generated from
[tools/edges.tsv](tools/edges.tsv).

## Shape of the programme

| Semester | Courses | ECTS | What the semester does |
|---|---|---|---|
| 1 | AROZ, BSR, MBP, NPR, PSIEC, TI, ZSK | 28 | Seven foundations, one for each layer: distributed algorithms, security mechanisms, correct concurrent code, middleware, sockets, the web, and a single machine. |
| 2 | KSCH, RBD, SRDS, SWN, ZSR | 23 | The same layers at scale: the datacentre, replicated data, thousands of nodes, failures, and operations. |
| 3 | PSR, ZBIT | 8 | Synthesis: designing a cloud application, and managing security as risk, policy and audit. |

The thesis follows semester 3. Nine of the fourteen cards list research skills next to the engineering ones: planning experiments,
formulating and verifying hypotheses, and tasks with a research component.

The PSR project is checked against the AWS Well-Architected Framework. Five of its six pillars
correspond to earlier courses:

| Pillar | Courses |
|---|---|
| Operational excellence | ZSR, ZSK |
| Security | BSR, ZBIT |
| Reliability | SWN, AROZ, RBD |
| Performance efficiency | SRDS, KSCH, PSIEC (concurrent servers) |
| Cost optimisation | KSCH (billing models) |

The sixth pillar, sustainability, has no course.

## How the links were found

The cards themselves state only three dependencies:

- SRDS requires knowledge of distributed algorithms (AROZ).
- SWN requires distributed shared memory (AROZ 03).
- ZBIT builds on "knowledge from previous courses on protection mechanisms" (BSR).

Links that follow from these three are marked *(card)*. Every other link comes from the topic lists: the same concept,
tool or paper appears on two cards. Examples are Cassandra in RBD and SRDS, DRBD in KSCH and SWN, and monitors in NPR and MBP.

In the links below, an arrow means the target uses an idea from the source. It does not mean the source must come first:
the courses of one semester run at the same time. ↔ marks one idea taught from two sides.

## Recurring ideas

A few ideas come back in several courses, each time at a larger scale. Following one of them is a quick way to see
why the courses belong to one programme.

- **Happens-before.** Lamport's relation and vector clocks ([AROZ 06](semester-1/distributed-algorithms/06-physical-and-logical-clocks/)) order
  memory accesses in race detectors: ThreadSanitizer keeps a vector clock per thread ([MBP 03](semester-1/secure-programming/03-dynamic-race-detection/)).
  The Java memory model defines what a read may see by the same relation ([MBP 07](semester-1/secure-programming/07-memory-models/)).
  Vector clocks then detect concurrent updates in replicated stores ([RBD 08](semester-2/distributed-databases/), [SRDS 02](semester-2/large-scale-distributed-systems/)), and a trace
  follows one request through services by its causal history ([PSR 05](semester-3/distributed-systems-design/)).
- **Mutual exclusion at every scale.** A spinlock on one machine ([MBP 01](semester-1/secure-programming/01-low-level-synchronization/)), a monitor
  ([NPR 01](semester-1/distributed-processing-tools/01-posix-threads-and-monitors/), [MBP 02](semester-1/secure-programming/02-monitors-and-read-write-locks/)), a monitor across
  processes ([NPR 07](semester-1/distributed-processing-tools/07-distributed-monitor/)), message-passing algorithms
  ([AROZ 07](semester-1/distributed-algorithms/07-distributed-mutual-exclusion/)), distributed locking of data ([RBD 05](semester-2/distributed-databases/)). Tickets recur:
  the ticket lock and Lamport's bakery in shared memory, Ricart-Agrawala's timestamps over messages.
- **Agreement at every scale.** Compare-and-swap is consensus among threads ([MBP 06](semester-1/secure-programming/06-linearizability/)),
  Paxos is consensus among processes that may crash ([SWN 04](semester-2/dependable-systems/04-consensus/)), and atomic commit is agreement on one
  bit where every participant has a veto ([RBD 06](semester-2/distributed-databases/06-atomic-commit/)). etcd runs Raft under Kubernetes
  ([ZSR 08](semester-2/distributed-systems-management/)). Byzantine agreement ([SWN 05](semester-2/dependable-systems/)) is the problem a blockchain solves with open membership ([SRDS 10](semester-2/large-scale-distributed-systems/)).
- **A log you can replay.** Checkpoints and message logs recover a crashed process ([SWN 02, SWN 03](semester-2/dependable-systems/)),
  Kafka-style logs keep a stream of events durable and replayable ([SRDS 06](semester-2/large-scale-distributed-systems/)), and Spark replays lineage instead of
  logging the data ([SRDS 04](semester-2/large-scale-distributed-systems/)).
- **Giving up order to stay fast or available.** Hardware relaxes sequential consistency ([MBP 07](semester-1/secure-programming/07-memory-models/)),
  replicas relax it under partitions ([AROZ 03, AROZ 05](semester-1/distributed-algorithms/)), and CRDTs make the weaker result converge by
  construction ([MBP 09](semester-1/secure-programming/09-crdts-and-eventual-consistency/), [SRDS 02](semester-2/large-scale-distributed-systems/)).
- **One run, or every run.** A race detector checks the run it sees ([MBP 03](semester-1/secure-programming/03-dynamic-race-detection/)), a model
  checker explores every interleaving of a bounded model ([MBP 04](semester-1/secure-programming/04-static-analysis-and-model-checking/)), and the
  same idea checks protocols: TLC on Paxos and 2PC ([SWN 04](semester-2/dependable-systems/04-consensus/), [RBD 06](semester-2/distributed-databases/06-atomic-commit/)).
  Property-based tests sit in between: many random runs, shrunk to the smallest failing one
  ([MBP 09](semester-1/secure-programming/09-crdts-and-eventual-consistency/)).

## Hubs

- AROZ feeds the most: 22 topic links into six courses. It draws on a single link from another course, IP multicast from PSIEC 10.
- PSR draws on the most: 18 topic links from nine courses.
- ZSK and PSIEC draw on no other course in the programme. Between them they feed 22 links.
- Two chains have three or more links at every step. Infrastructure runs ZSK → KSCH → ZSR → PSR, and security runs PSIEC → BSR → ZBIT.

<!-- map:hubs:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

| Course | Sem. | Feeds into | Builds on | Shared | Courses fed | Courses drawn on |
|---|---|---|---|---|---|---|
| [AROZ Distributed Algorithms](semester-1/distributed-algorithms/) | 1 | 22 | 1 | 2 | 6 | 1 |
| [BSR Distributed Systems Security](semester-1/distributed-systems-security/) | 1 | 7 | 10 | 2 | 1 | 4 |
| [MBP Safety-Oriented Programming](semester-1/secure-programming/) | 1 | 5 | 4 | 6 | 4 | 1 |
| [NPR Distributed Processing Tools](semester-1/distributed-processing-tools/) | 1 | 7 | 2 | 6 | 4 | 1 |
| [PSIEC Network Programming](semester-1/network-programming/) | 1 | 12 | 0 | 2 | 6 | 0 |
| [TI Internet Technologies for Distributed Processing](semester-1/internet-technologies/) | 1 | 4 | 5 | 2 | 2 | 2 |
| [ZSK System Administration](semester-1/systems-administration/) | 1 | 10 | 0 | 0 | 6 | 0 |
| [KSCH Construction of Cloud Computing Systems](semester-2/cloud-systems-engineering/) | 2 | 4 | 6 | 3 | 2 | 3 |
| [RBD Distributed Databases](semester-2/distributed-databases/) | 2 | 5 | 5 | 2 | 3 | 2 |
| [SRDS Large Scale Distributed Systems](semester-2/large-scale-distributed-systems/) | 2 | 3 | 13 | 1 | 3 | 6 |
| [SWN High-Reliability Systems](semester-2/dependable-systems/) | 2 | 8 | 12 | 2 | 3 | 5 |
| [ZSR Distributed Systems Management](semester-2/distributed-systems-management/) | 2 | 6 | 10 | 1 | 1 | 6 |
| [PSR Distributed Systems Design](semester-3/distributed-systems-design/) | 3 | 0 | 18 | 1 | 0 | 9 |
| [ZBIT IT Systems Security Management](semester-3/it-security-management/) | 3 | 0 | 7 | 2 | 0 | 1 |

Counts are topic links; the last two columns count distinct courses.

<!-- map:hubs:end -->

## Course graph

The number on an arrow counts the topic links between two courses. Thick arrows have three or more.
The shape of a box shows its semester: a rectangle is semester 1, a rounded box semester 2, and a stadium semester 3.

<!-- map:courses:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

```mermaid
flowchart TB
  AROZ["AROZ<br/>Distributed Algorithms"]
  BSR["BSR<br/>Distributed Systems Security"]
  MBP["MBP<br/>Safety-Oriented Programming"]
  NPR["NPR<br/>Distributed Processing Tools"]
  PSIEC["PSIEC<br/>Network Programming"]
  TI["TI<br/>Internet Technologies for Distributed Processing"]
  ZSK["ZSK<br/>System Administration"]
  KSCH("KSCH<br/>Construction of Cloud Computing Systems")
  RBD("RBD<br/>Distributed Databases")
  SRDS("SRDS<br/>Large Scale Distributed Systems")
  SWN("SWN<br/>High-Reliability Systems")
  ZSR("ZSR<br/>Distributed Systems Management")
  PSR(["PSR<br/>Distributed Systems Design"])
  ZBIT(["ZBIT<br/>IT Systems Security Management"])
  AROZ ==>|5| MBP
  AROZ ==>|3| NPR
  AROZ ==>|4| RBD
  AROZ ==>|4| SRDS
  AROZ ==>|7| SWN
  AROZ -->|1| PSR
  BSR <-->|1| KSCH
  BSR <-->|1| ZSR
  BSR ==>|7| ZBIT
  MBP -->|1| BSR
  MBP <==>|4| NPR
  MBP <-->|1| TI
  MBP -->|1| RBD
  MBP -->|2| SRDS
  MBP -->|1| ZSR
  NPR <-->|1| PSIEC
  NPR ==>|3| TI
  NPR -->|1| SRDS
  NPR -->|1| SWN
  NPR -->|2| PSR
  PSIEC -->|1| AROZ
  PSIEC ==>|5| BSR
  PSIEC ==>|3| TI
  PSIEC -->|1| KSCH
  PSIEC -->|1| SWN
  PSIEC -->|2| ZSR
  TI -->|2| BSR
  TI -->|2| PSR
  ZSK -->|2| BSR
  ZSK ==>|4| KSCH
  ZSK -->|1| SRDS
  ZSK -->|1| SWN
  ZSK -->|1| ZSR
  ZSK -->|1| PSR
  KSCH <-->|1| RBD
  KSCH <-->|1| SWN
  KSCH ==>|3| ZSR
  KSCH -->|1| PSR
  RBD ==>|3| SRDS
  RBD -->|2| SWN
  RBD -->|1| PSR
  SRDS -->|1| KSCH
  SRDS -->|1| ZSR
  SRDS -->|1| PSR
  SWN ==>|3| SRDS
  SWN -->|2| ZSR
  SWN ==>|3| PSR
  SWN <-->|1| ZBIT
  ZSR ==>|6| PSR
  PSR <-->|1| ZBIT
```

<!-- map:courses:end -->

## Threads

Each thread follows one line of ideas across the courses. A topic that has no folder yet links to its course.

### Data: consistency, replication, partitioning

How copies of data stay consistent, from memory models to multi-region databases.

<!-- map:thread:data:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

```mermaid
flowchart LR
  subgraph AROZ["AROZ · Distributed Algorithms"]
    AROZ_03["03 Data-centric consistency (DSM)"]
    AROZ_04["04 Client-centric consistency"]
    AROZ_05["05 CAP and PACELC"]
    AROZ_06["06 Physical and logical clocks"]
  end
  subgraph MBP["MBP · Safety-Oriented Programming"]
    MBP_05["05 Transactional memory"]
    MBP_06["06 Linearizability"]
    MBP_07["07 Memory models"]
    MBP_09["09 CRDTs and eventual consistency"]
  end
  subgraph ZSK["ZSK · System Administration"]
    ZSK_05["05 Distributed file systems"]
  end
  subgraph KSCH["KSCH · Construction of Cloud Computing Systems"]
    KSCH_05["05 Scale-out storage"]
  end
  subgraph RBD["RBD · Distributed Databases"]
    RBD_02["02 Fragmentation"]
    RBD_03["03 Data allocation"]
    RBD_04["04 Distributed query processing"]
    RBD_05["05 Distributed concurrency control"]
    RBD_08["08 Multi-master replication and conflicts"]
    RBD_09["09 Distributed NoSQL"]
  end
  subgraph SRDS["SRDS · Large Scale Distributed Systems"]
    SRDS_02["02 NoSQL internals"]
    SRDS_03["03 Cassandra in practice"]
    SRDS_04["04 Spark and RDDs"]
    SRDS_06["06 Distributed file systems and queues"]
    SRDS_07["07 Peer-to-peer systems and DHTs"]
  end
  subgraph SWN["SWN · High-Reliability Systems"]
    SWN_03["03 Message logging"]
  end
  subgraph PSR["PSR · Distributed Systems Design"]
    PSR_04["04 Geo-distributed applications"]
  end
  AROZ_03 --> MBP_06
  AROZ_03 --> MBP_07
  AROZ_04 --> MBP_09
  AROZ_04 --> RBD_08
  AROZ_05 --> RBD_08
  AROZ_06 --> RBD_08
  AROZ_06 --> SRDS_02
  AROZ_05 --> SRDS_03
  AROZ_05 --> PSR_04
  MBP_05 --> RBD_05
  MBP_09 --> SRDS_02
  RBD_02 --> SRDS_02
  RBD_04 --> SRDS_04
  RBD_09 <--> SRDS_03
  RBD_08 --> PSR_04
  SRDS_07 --> KSCH_05
  ZSK_05 --> SRDS_06
  RBD_03 <--> KSCH_05
  SWN_03 --> SRDS_06
```

| From | | To | What |
|---|---|---|---|
| [AROZ 03 Data-centric consistency (DSM)](semester-1/distributed-algorithms/) | → | [MBP 06 Linearizability](semester-1/secure-programming/06-linearizability/) | atomic consistency, stated for objects, is linearizability |
| [AROZ 03 Data-centric consistency (DSM)](semester-1/distributed-algorithms/) | → | [MBP 07 Memory models](semester-1/secure-programming/07-memory-models/) | sequential consistency is the model that memory models relax |
| [AROZ 04 Client-centric consistency](semester-1/distributed-algorithms/) | → | [MBP 09 CRDTs and eventual consistency](semester-1/secure-programming/09-crdts-and-eventual-consistency/) | eventual consistency, made conflict-free by construction |
| [AROZ 04 Client-centric consistency](semester-1/distributed-algorithms/) | → | [RBD 08 Multi-master replication and conflicts](semester-2/distributed-databases/) | client-centric guarantees under multi-master replication |
| [AROZ 05 CAP and PACELC](semester-1/distributed-algorithms/) | → | [RBD 08 Multi-master replication and conflicts](semester-2/distributed-databases/) | the CAP theorem, applied to asynchronous replication |
| [AROZ 06 Physical and logical clocks](semester-1/distributed-algorithms/06-physical-and-logical-clocks/) | → | [RBD 08 Multi-master replication and conflicts](semester-2/distributed-databases/) | vector clocks detect concurrent updates |
| [AROZ 06 Physical and logical clocks](semester-1/distributed-algorithms/06-physical-and-logical-clocks/) | → | [SRDS 02 NoSQL internals](semester-2/large-scale-distributed-systems/) | vector clocks as Dynamo's data versioning *(card)* |
| [AROZ 05 CAP and PACELC](semester-1/distributed-algorithms/) | → | [SRDS 03 Cassandra in practice](semester-2/large-scale-distributed-systems/) | PACELC explains Cassandra's tunable consistency *(card)* |
| [AROZ 05 CAP and PACELC](semester-1/distributed-algorithms/) | → | [PSR 04 Geo-distributed applications](semester-3/distributed-systems-design/) | the latency-consistency trade-off behind multi-region designs |
| [MBP 05 Transactional memory](semester-1/secure-programming/05-transactional-memory/) | → | [RBD 05 Distributed concurrency control](semester-2/distributed-databases/) | serializable transactions, first over memory, then across sites |
| [MBP 09 CRDTs and eventual consistency](semester-1/secure-programming/09-crdts-and-eventual-consistency/) | → | [SRDS 02 NoSQL internals](semester-2/large-scale-distributed-systems/) | CRDTs as an alternative to merging divergent versions in the application |
| [RBD 02 Fragmentation](semester-2/distributed-databases/) | → | [SRDS 02 NoSQL internals](semester-2/large-scale-distributed-systems/) | horizontal fragmentation becomes consistent-hash partitioning |
| [RBD 04 Distributed query processing](semester-2/distributed-databases/) | → | [SRDS 04 Spark and RDDs](semester-2/large-scale-distributed-systems/) | minimising data shipped between sites, the cost Spark's shuffles also pay |
| [RBD 09 Distributed NoSQL](semester-2/distributed-databases/) | ↔ | [SRDS 03 Cassandra in practice](semester-2/large-scale-distributed-systems/) | Cassandra, from the database side and from the systems side |
| [RBD 08 Multi-master replication and conflicts](semester-2/distributed-databases/) | → | [PSR 04 Geo-distributed applications](semester-3/distributed-systems-design/) | multi-master replication is what multi-region writes need |
| [SRDS 07 Peer-to-peer systems and DHTs](semester-2/large-scale-distributed-systems/) | → | [KSCH 05 Scale-out storage](semester-2/cloud-systems-engineering/) | placement by hashing with no central directory, as in Ceph's CRUSH |
| [ZSK 05 Distributed file systems](semester-1/systems-administration/) | → | [SRDS 06 Distributed file systems and queues](semester-2/large-scale-distributed-systems/) | GFS, the design that HDFS-style storage follows |
| [RBD 03 Data allocation](semester-2/distributed-databases/) | ↔ | [KSCH 05 Scale-out storage](semester-2/cloud-systems-engineering/) | placing data on sites: an allocation heuristic in distributed databases, a placement function (CRUSH) in Ceph |
| [SWN 03 Message logging](semester-2/dependable-systems/) | → | [SRDS 06 Distributed file systems and queues](semester-2/large-scale-distributed-systems/) | a durable log of messages, replayed to rebuild state, is the idea behind Kafka-style logs |

<!-- map:thread:data:end -->

### Agreement and fault tolerance

What processes can agree on when some of them fail, and how a system recovers.

<!-- map:thread:agreement:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

```mermaid
flowchart LR
  subgraph AROZ["AROZ · Distributed Algorithms"]
    AROZ_01["01 System models and architectures"]
    AROZ_02["02 Broadcast and group communication"]
    AROZ_03["03 Data-centric consistency (DSM)"]
    AROZ_06["06 Physical and logical clocks"]
    AROZ_07["07 Distributed mutual exclusion"]
    AROZ_08["08 Leader election"]
    AROZ_10["10 Distributed deadlock detection"]
  end
  subgraph MBP["MBP · Safety-Oriented Programming"]
    MBP_10["10 Actors and message passing"]
  end
  subgraph NPR["NPR · Distributed Processing Tools"]
    NPR_04["04 Remote procedure call"]
  end
  subgraph PSIEC["PSIEC · Network Programming"]
    PSIEC_07["07 SCTP"]
  end
  subgraph ZSK["ZSK · System Administration"]
    ZSK_03["03 Backup and recovery"]
  end
  subgraph KSCH["KSCH · Construction of Cloud Computing Systems"]
    KSCH_04["04 Storage networks"]
  end
  subgraph RBD["RBD · Distributed Databases"]
    RBD_05["05 Distributed concurrency control"]
    RBD_06["06 Atomic commit: 2PC and 3PC"]
    RBD_07["07 Replication"]
  end
  subgraph SRDS["SRDS · Large Scale Distributed Systems"]
    SRDS_04["04 Spark and RDDs"]
    SRDS_10["10 Blockchain"]
  end
  subgraph SWN["SWN · High-Reliability Systems"]
    SWN_01["01 Dependability concepts"]
    SWN_02["02 Checkpointing and rollback recovery"]
    SWN_04["04 Consensus"]
    SWN_05["05 Byzantine agreement"]
    SWN_06["06 Replication and group communication"]
    SWN_07["07 Failure detectors"]
    SWN_08["08 Self-stabilization"]
    SWN_09["09 Token loss detection"]
    SWN_10["10 High-availability clusters"]
  end
  subgraph ZSR["ZSR · Distributed Systems Management"]
    ZSR_05["05 Autoscaling and self-healing"]
    ZSR_08["08 Container orchestration"]
  end
  subgraph PSR["PSR · Distributed Systems Design"]
    PSR_02["02 High availability"]
    PSR_03["03 Disaster recovery"]
  end
  AROZ_01 --> SWN_04
  AROZ_01 --> SWN_07
  AROZ_02 --> SWN_06
  AROZ_03 --> SWN_02
  AROZ_06 --> SWN_02
  AROZ_07 --> SWN_09
  AROZ_08 --> SWN_06
  AROZ_10 --> RBD_05
  NPR_04 --> SWN_01
  RBD_06 --> SWN_04
  RBD_07 --> SWN_06
  ZSK_03 --> SWN_02
  SWN_02 --> SRDS_04
  SWN_05 --> SRDS_10
  SWN_07 --> ZSR_05
  SWN_08 --> ZSR_08
  MBP_10 --> ZSR_05
  SWN_10 <--> KSCH_04
  SWN_06 --> PSR_02
  SWN_10 --> PSR_02
  SWN_02 --> PSR_03
  ZSK_03 --> PSR_03
  PSIEC_07 --> SWN_07
```

| From | | To | What |
|---|---|---|---|
| [AROZ 01 System models and architectures](semester-1/distributed-algorithms/) | → | [SWN 04 Consensus](semester-2/dependable-systems/04-consensus/) | synchrony assumptions decide whether consensus is solvable (FLP) |
| [AROZ 01 System models and architectures](semester-1/distributed-algorithms/) | → | [SWN 07 Failure detectors](semester-2/dependable-systems/) | failure models, made operational as failure detectors |
| [AROZ 02 Broadcast and group communication](semester-1/distributed-algorithms/) | → | [SWN 06 Replication and group communication](semester-2/dependable-systems/) | reliable and total-order broadcast underpin group communication |
| [AROZ 03 Data-centric consistency (DSM)](semester-1/distributed-algorithms/) | → | [SWN 02 Checkpointing and rollback recovery](semester-2/dependable-systems/) | restoring the state of distributed shared memory *(card)* |
| [AROZ 06 Physical and logical clocks](semester-1/distributed-algorithms/06-physical-and-logical-clocks/) | → | [SWN 02 Checkpointing and rollback recovery](semester-2/dependable-systems/) | logical time and consistent global states give recovery lines |
| [AROZ 07 Distributed mutual exclusion](semester-1/distributed-algorithms/07-distributed-mutual-exclusion/) | → | [SWN 09 Token loss detection](semester-2/dependable-systems/) | token-based mutual exclusion, and detecting a lost token |
| [AROZ 08 Leader election](semester-1/distributed-algorithms/) | → | [SWN 06 Replication and group communication](semester-2/dependable-systems/) | an elected leader acts as the primary in passive replication |
| [AROZ 10 Distributed deadlock detection](semester-1/distributed-algorithms/) | → | [RBD 05 Distributed concurrency control](semester-2/distributed-databases/) | deadlock detection models applied to distributed transactions |
| [NPR 04 Remote procedure call](semester-1/distributed-processing-tools/04-remote-procedure-call/) | → | [SWN 01 Dependability concepts](semester-2/dependable-systems/) | RPC failure semantics (at-most-once, at-least-once) as failure models |
| [RBD 06 Atomic commit: 2PC and 3PC](semester-2/distributed-databases/06-atomic-commit/) | → | [SWN 04 Consensus](semester-2/dependable-systems/04-consensus/) | 2PC blocks when the coordinator fails; non-blocking commit is an agreement problem |
| [RBD 07 Replication](semester-2/distributed-databases/) | → | [SWN 06 Replication and group communication](semester-2/dependable-systems/) | replicating data, then replicating processes |
| [ZSK 03 Backup and recovery](semester-1/systems-administration/) | → | [SWN 02 Checkpointing and rollback recovery](semester-2/dependable-systems/) | backup and restore in practice; rollback recovery is the theory |
| [SWN 02 Checkpointing and rollback recovery](semester-2/dependable-systems/) | → | [SRDS 04 Spark and RDDs](semester-2/large-scale-distributed-systems/) | checkpointing, compared with Spark's recomputation from lineage |
| [SWN 05 Byzantine agreement](semester-2/dependable-systems/) | → | [SRDS 10 Blockchain](semester-2/large-scale-distributed-systems/) | Byzantine agreement, the problem a public blockchain has to solve |
| [SWN 07 Failure detectors](semester-2/dependable-systems/) | → | [ZSR 05 Autoscaling and self-healing](semester-2/distributed-systems-management/) | failure detection becomes health checks and self-healing |
| [SWN 08 Self-stabilization](semester-2/dependable-systems/08-self-stabilization/) | → | [ZSR 08 Container orchestration](semester-2/distributed-systems-management/) | converging to a legal state from any state, like Kubernetes reconciliation loops |
| [MBP 10 Actors and message passing](semester-1/secure-programming/10-actors-and-message-passing/) | → | [ZSR 05 Autoscaling and self-healing](semester-2/distributed-systems-management/) | let-it-crash supervision, the idea behind restart policies |
| [SWN 10 High-availability clusters](semester-2/dependable-systems/) | ↔ | [KSCH 04 Storage networks](semester-2/cloud-systems-engineering/) | DRBD block replication, in HA clusters and in storage |
| [SWN 06 Replication and group communication](semester-2/dependable-systems/) | → | [PSR 02 High availability](semester-3/distributed-systems-design/) | active and passive replication behind highly available services |
| [SWN 10 High-availability clusters](semester-2/dependable-systems/) | → | [PSR 02 High availability](semester-3/distributed-systems-design/) | HA clusters on premises; the same goals in a public cloud |
| [SWN 02 Checkpointing and rollback recovery](semester-2/dependable-systems/) | → | [PSR 03 Disaster recovery](semester-3/distributed-systems-design/) | recovery lines and output commit; RPO and RTO in disaster recovery |
| [ZSK 03 Backup and recovery](semester-1/systems-administration/) | → | [PSR 03 Disaster recovery](semester-3/distributed-systems-design/) | backup schemes, the basis of the backup-and-restore DR level |
| [PSIEC 07 SCTP](semester-1/network-programming/07-sctp/) | → | [SWN 07 Failure detectors](semester-2/dependable-systems/) | SCTP heartbeats and RTO form a timeout-based failure detector, accurate only while delays stay bounded |

<!-- map:thread:agreement:end -->

### Concurrency and communication

Programming models for concurrent and communicating processes, from monitors to microservice APIs.

<!-- map:thread:concurrency:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

```mermaid
flowchart LR
  subgraph AROZ["AROZ · Distributed Algorithms"]
    AROZ_02["02 Broadcast and group communication"]
    AROZ_03["03 Data-centric consistency (DSM)"]
    AROZ_06["06 Physical and logical clocks"]
    AROZ_07["07 Distributed mutual exclusion"]
  end
  subgraph MBP["MBP · Safety-Oriented Programming"]
    MBP_01["01 Low-level synchronization"]
    MBP_02["02 Monitors and read-write locks"]
    MBP_03["03 Dynamic data-race detection"]
    MBP_05["05 Transactional memory"]
    MBP_07["07 Memory models"]
    MBP_08["08 Fork-join parallelism"]
    MBP_10["10 Actors and message passing"]
  end
  subgraph NPR["NPR · Distributed Processing Tools"]
    NPR_01["01 POSIX threads and monitors"]
    NPR_02["02 Java concurrency"]
    NPR_03["03 Data serialization"]
    NPR_04["04 Remote procedure call"]
    NPR_05["05 Distributed objects"]
    NPR_07["07 Project: a distributed monitor"]
    NPR_08["08 Message-oriented middleware"]
    NPR_09["09 Tuple spaces"]
    NPR_10["10 Concurrency in Ada"]
  end
  subgraph PSIEC["PSIEC · Network Programming"]
    PSIEC_01["01 Sockets refresher"]
    PSIEC_09["09 Concurrent server architectures"]
    PSIEC_11["11 Application protocols with libcurl"]
  end
  subgraph TI["TI · Internet Technologies for Distributed Processing"]
    TI_01["01 HTML5 web APIs"]
    TI_03["03 WebSocket"]
    TI_04["04 SOA, SOAP and WSDL"]
    TI_05["05 REST and resource-oriented design"]
    TI_06["06 Asynchronous servers in Python"]
  end
  subgraph SRDS["SRDS · Large Scale Distributed Systems"]
    SRDS_04["04 Spark and RDDs"]
    SRDS_06["06 Distributed file systems and queues"]
    SRDS_07["07 Peer-to-peer systems and DHTs"]
  end
  subgraph PSR["PSR · Distributed Systems Design"]
    PSR_01["01 Cloud architecture and microservices"]
    PSR_06["06 Serverless architectures"]
  end
  NPR_01 <--> MBP_02
  NPR_10 <--> MBP_05
  NPR_02 <--> MBP_07
  AROZ_07 --> NPR_07
  AROZ_02 <--> NPR_08
  AROZ_02 --> SRDS_07
  AROZ_03 --> NPR_09
  NPR_04 --> TI_05
  NPR_03 --> TI_04
  PSIEC_09 --> TI_06
  PSIEC_01 --> TI_03
  PSIEC_11 <--> TI_05
  MBP_08 --> SRDS_04
  NPR_08 --> SRDS_06
  NPR_04 --> PSR_01
  TI_04 --> PSR_01
  TI_05 --> PSR_01
  NPR_08 --> PSR_06
  SRDS_06 --> PSR_06
  NPR_01 <--> MBP_01
  AROZ_07 <--> MBP_01
  AROZ_06 --> MBP_03
  TI_01 <--> MBP_10
  NPR_05 --> TI_04
```

| From | | To | What |
|---|---|---|---|
| [NPR 01 POSIX threads and monitors](semester-1/distributed-processing-tools/01-posix-threads-and-monitors/) | ↔ | [MBP 02 Monitors and read-write locks](semester-1/secure-programming/02-monitors-and-read-write-locks/) | monitors, in C with POSIX threads and in C# and Java |
| [NPR 10 Concurrency in Ada](semester-1/distributed-processing-tools/10-ada-concurrency/) | ↔ | [MBP 05 Transactional memory](semester-1/secure-programming/05-transactional-memory/) | Ada protected objects with barriers are conditional critical regions |
| [NPR 02 Java concurrency](semester-1/distributed-processing-tools/02-java-concurrency/) | ↔ | [MBP 07 Memory models](semester-1/secure-programming/07-memory-models/) | java.util.concurrent rests on the Java memory model's happens-before |
| [AROZ 07 Distributed mutual exclusion](semester-1/distributed-algorithms/07-distributed-mutual-exclusion/) | → | [NPR 07 Project: a distributed monitor](semester-1/distributed-processing-tools/07-distributed-monitor/) | distributed mutual exclusion, implemented in the distributed monitor |
| [AROZ 02 Broadcast and group communication](semester-1/distributed-algorithms/) | ↔ | [NPR 08 Message-oriented middleware](semester-1/distributed-processing-tools/08-message-oriented-middleware/) | publish-subscribe, as a communication model and as middleware |
| [AROZ 02 Broadcast and group communication](semester-1/distributed-algorithms/) | → | [SRDS 07 Peer-to-peer systems and DHTs](semester-2/large-scale-distributed-systems/) | epidemic and gossip protocols reappear in peer sampling and membership *(card)* |
| [AROZ 03 Data-centric consistency (DSM)](semester-1/distributed-algorithms/) | → | [NPR 09 Tuple spaces](semester-1/distributed-processing-tools/09-tuple-spaces/) | shared memory between processes, addressed by content in tuple spaces |
| [NPR 04 Remote procedure call](semester-1/distributed-processing-tools/04-remote-procedure-call/) | → | [TI 05 REST and resource-oriented design](semester-1/internet-technologies/05-rest-and-resource-oriented-design/) | idempotent, stateless RPC services; the same concerns in REST |
| [NPR 03 Data serialization](semester-1/distributed-processing-tools/03-data-serialization/) | → | [TI 04 SOA, SOAP and WSDL](semester-1/internet-technologies/) | describing data and interfaces: XDR and protobuf, then XML Schema and WSDL |
| [PSIEC 09 Concurrent server architectures](semester-1/network-programming/) | → | [TI 06 Asynchronous servers in Python](semester-1/internet-technologies/) | select, poll and epoll sit under asyncio and Tornado event loops |
| [PSIEC 01 Sockets refresher](semester-1/network-programming/01-sockets-refresher/) | → | [TI 03 WebSocket](semester-1/internet-technologies/03-websocket/) | framing messages on a TCP byte stream, as WebSocket frames do |
| [PSIEC 11 Application protocols with libcurl](semester-1/network-programming/11-application-protocols-with-libcurl/) | ↔ | [TI 05 REST and resource-oriented design](semester-1/internet-technologies/05-rest-and-resource-oriented-design/) | HTTP from a C client library and HTTP as an architectural style |
| [MBP 08 Fork-join parallelism](semester-1/secure-programming/08-fork-join-parallelism/) | → | [SRDS 04 Spark and RDDs](semester-2/large-scale-distributed-systems/) | computation DAGs, work and span; Spark schedules a DAG of stages |
| [NPR 08 Message-oriented middleware](semester-1/distributed-processing-tools/08-message-oriented-middleware/) | → | [SRDS 06 Distributed file systems and queues](semester-2/large-scale-distributed-systems/) | message queues; distributed logs and queueing systems at scale |
| [NPR 04 Remote procedure call](semester-1/distributed-processing-tools/04-remote-procedure-call/) | → | [PSR 01 Cloud architecture and microservices](semester-3/distributed-systems-design/) | RPC and gRPC as calls between microservices |
| [TI 04 SOA, SOAP and WSDL](semester-1/internet-technologies/) | → | [PSR 01 Cloud architecture and microservices](semester-3/distributed-systems-design/) | service-oriented architecture, the predecessor of microservices |
| [TI 05 REST and resource-oriented design](semester-1/internet-technologies/05-rest-and-resource-oriented-design/) | → | [PSR 01 Cloud architecture and microservices](semester-3/distributed-systems-design/) | resource-oriented REST APIs for microservices |
| [NPR 08 Message-oriented middleware](semester-1/distributed-processing-tools/08-message-oriented-middleware/) | → | [PSR 06 Serverless architectures](semester-3/distributed-systems-design/) | queues and publish-subscribe drive event-driven functions |
| [SRDS 06 Distributed file systems and queues](semester-2/large-scale-distributed-systems/) | → | [PSR 06 Serverless architectures](semester-3/distributed-systems-design/) | distributed queues for fan-out and fan-in |
| [NPR 01 POSIX threads and monitors](semester-1/distributed-processing-tools/01-posix-threads-and-monitors/) | ↔ | [MBP 01 Low-level synchronization](semester-1/secure-programming/01-low-level-synchronization/) | pthread mutexes and barriers, and the atomic instructions and spinning underneath them |
| [AROZ 07 Distributed mutual exclusion](semester-1/distributed-algorithms/07-distributed-mutual-exclusion/) | ↔ | [MBP 01 Low-level synchronization](semester-1/secure-programming/01-low-level-synchronization/) | mutual exclusion with tickets: Lamport's bakery and the ticket lock in shared memory, Ricart-Agrawala's timestamps over messages |
| [AROZ 06 Physical and logical clocks](semester-1/distributed-algorithms/06-physical-and-logical-clocks/) | → | [MBP 03 Dynamic data-race detection](semester-1/secure-programming/03-dynamic-race-detection/) | Lamport's happens-before and vector clocks, reused to order memory accesses in race detectors such as ThreadSanitizer |
| [TI 01 HTML5 web APIs](semester-1/internet-technologies/) | ↔ | [MBP 10 Actors and message passing](semester-1/secure-programming/10-actors-and-message-passing/) | Web Workers share nothing and communicate only by messages, as actors do |
| [NPR 05 Distributed objects](semester-1/distributed-processing-tools/05-distributed-objects/) | → | [TI 04 SOA, SOAP and WSDL](semester-1/internet-technologies/) | remote objects (Java RMI), then services called over HTTP with SOAP |

<!-- map:thread:concurrency:end -->

### Networking

Socket-level programming, which network security and network management build on.

<!-- map:thread:network:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

```mermaid
flowchart LR
  subgraph AROZ["AROZ · Distributed Algorithms"]
    AROZ_02["02 Broadcast and group communication"]
  end
  subgraph BSR["BSR · Distributed Systems Security"]
    BSR_03["03 DNSSEC"]
    BSR_05["05 VPNs: IPsec and OpenVPN"]
    BSR_06["06 Firewalls, IDS and IPS"]
    BSR_07["07 DDoS protection"]
  end
  subgraph NPR["NPR · Distributed Processing Tools"]
    NPR_06["06 ZeroMQ messaging patterns"]
  end
  subgraph PSIEC["PSIEC · Network Programming"]
    PSIEC_01["01 Sockets refresher"]
    PSIEC_03["03 Packet sockets"]
    PSIEC_04["04 libpcap and libnet"]
    PSIEC_05["05 Routing tables and netlink"]
    PSIEC_06["06 Raw IP sockets"]
    PSIEC_10["10 Broadcast and multicast"]
    PSIEC_12["12 SDN and OpenFlow"]
  end
  subgraph ZSR["ZSR · Distributed Systems Management"]
    ZSR_01["01 SNMP and network management"]
    ZSR_02["02 Flow monitoring"]
  end
  PSIEC_10 --> AROZ_02
  PSIEC_01 --> BSR_03
  PSIEC_03 --> BSR_06
  PSIEC_04 --> BSR_06
  PSIEC_05 --> BSR_05
  PSIEC_06 --> BSR_07
  PSIEC_04 --> ZSR_02
  PSIEC_12 --> ZSR_01
  NPR_06 <--> PSIEC_10
```

| From | | To | What |
|---|---|---|---|
| [PSIEC 10 Broadcast and multicast](semester-1/network-programming/10-broadcast-and-multicast/) | → | [AROZ 02 Broadcast and group communication](semester-1/distributed-algorithms/) | IP multicast is the unreliable layer reliable broadcast builds on |
| [PSIEC 01 Sockets refresher](semester-1/network-programming/01-sockets-refresher/) | → | [BSR 03 DNSSEC](semester-1/distributed-systems-security/) | name resolution, and what DNSSEC adds to it |
| [PSIEC 03 Packet sockets](semester-1/network-programming/03-packet-sockets/) | → | [BSR 06 Firewalls, IDS and IPS](semester-1/distributed-systems-security/) | reading raw frames, the way an IDS sees traffic |
| [PSIEC 04 libpcap and libnet](semester-1/network-programming/04-libpcap-and-libnet/) | → | [BSR 06 Firewalls, IDS and IPS](semester-1/distributed-systems-security/) | packet capture with libpcap, as IDS such as Snort and Suricata do it |
| [PSIEC 05 Routing tables and netlink](semester-1/network-programming/05-routing-tables-and-netlink/) | → | [BSR 05 VPNs: IPsec and OpenVPN](semester-1/distributed-systems-security/) | routing tables and PF_KEY key-management sockets, which IPsec uses |
| [PSIEC 06 Raw IP sockets](semester-1/network-programming/06-raw-ip-sockets/) | → | [BSR 07 DDoS protection](semester-1/distributed-systems-security/) | hand-crafted raw packets, the material of floods and spoofing |
| [PSIEC 04 libpcap and libnet](semester-1/network-programming/04-libpcap-and-libnet/) | → | [ZSR 02 Flow monitoring](semester-2/distributed-systems-management/) | per-packet capture; NetFlow and sFlow summarise traffic into flows |
| [PSIEC 12 SDN and OpenFlow](semester-1/network-programming/12-sdn-and-openflow/) | → | [ZSR 01 SNMP and network management](semester-2/distributed-systems-management/) | SDN controllers as a form of network management |
| [NPR 06 ZeroMQ messaging patterns](semester-1/distributed-processing-tools/06-zeromq/) | ↔ | [PSIEC 10 Broadcast and multicast](semester-1/network-programming/10-broadcast-and-multicast/) | publish-subscribe, in ZeroMQ at the application layer and with IP multicast at the network layer |

<!-- map:thread:network:end -->

### Infrastructure: machine, cluster, cloud

One Linux machine, then a cluster, then a public cloud.

<!-- map:thread:infra:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

```mermaid
flowchart LR
  subgraph AROZ["AROZ · Distributed Algorithms"]
    AROZ_09["09 Resource management and load balancing"]
  end
  subgraph PSIEC["PSIEC · Network Programming"]
    PSIEC_02["02 Interface configuration"]
  end
  subgraph ZSK["ZSK · System Administration"]
    ZSK_01["01 Local file systems"]
    ZSK_02["02 Software packaging"]
    ZSK_05["05 Distributed file systems"]
  end
  subgraph KSCH["KSCH · Construction of Cloud Computing Systems"]
    KSCH_01["01 Virtualization"]
    KSCH_02["02 Containers"]
    KSCH_03["03 Cloud service models"]
    KSCH_04["04 Storage networks"]
    KSCH_05["05 Scale-out storage"]
    KSCH_06["06 Remote hardware management"]
  end
  subgraph SRDS["SRDS · Large Scale Distributed Systems"]
    SRDS_05["05 Cluster resource managers"]
  end
  subgraph ZSR["ZSR · Distributed Systems Management"]
    ZSR_01["01 SNMP and network management"]
    ZSR_03["03 Public cloud basics"]
    ZSR_04["04 Configuration management"]
    ZSR_05["05 Autoscaling and self-healing"]
    ZSR_06["06 Monitoring and time series"]
    ZSR_07["07 Log monitoring"]
    ZSR_08["08 Container orchestration"]
    ZSR_09["09 Service mesh"]
  end
  subgraph PSR["PSR · Distributed Systems Design"]
    PSR_01["01 Cloud architecture and microservices"]
    PSR_02["02 High availability"]
    PSR_05["05 Observability"]
    PSR_06["06 Serverless architectures"]
    PSR_07["07 CI/CD and infrastructure as code"]
  end
  ZSK_01 --> KSCH_02
  ZSK_01 --> KSCH_04
  ZSK_02 --> KSCH_02
  ZSK_02 --> ZSR_04
  ZSK_05 --> KSCH_05
  KSCH_01 --> ZSR_03
  KSCH_02 --> ZSR_08
  KSCH_06 --> ZSR_01
  AROZ_09 --> SRDS_05
  SRDS_05 --> ZSR_08
  KSCH_03 --> PSR_06
  ZSR_04 --> PSR_07
  ZSR_06 --> PSR_05
  ZSR_07 --> PSR_05
  ZSR_08 --> PSR_01
  ZSR_09 --> PSR_01
  ZSR_05 --> PSR_02
  PSIEC_02 --> KSCH_02
```

| From | | To | What |
|---|---|---|---|
| [ZSK 01 Local file systems](semester-1/systems-administration/) | → | [KSCH 02 Containers](semester-2/cloud-systems-engineering/) | union file systems and copy-on-write become container image layers |
| [ZSK 01 Local file systems](semester-1/systems-administration/) | → | [KSCH 04 Storage networks](semester-2/cloud-systems-engineering/) | volume managers, snapshots and thin provisioning, scaled to SAN |
| [ZSK 02 Software packaging](semester-1/systems-administration/) | → | [KSCH 02 Containers](semester-2/cloud-systems-engineering/) | packages and dependencies; container images ship software differently |
| [ZSK 02 Software packaging](semester-1/systems-administration/) | → | [ZSR 04 Configuration management](semester-2/distributed-systems-management/) | packages and repositories, installed by configuration management |
| [ZSK 05 Distributed file systems](semester-1/systems-administration/) | → | [KSCH 05 Scale-out storage](semester-2/cloud-systems-engineering/) | NFS and AFS semantics; Ceph and GlusterFS at cluster scale |
| [KSCH 01 Virtualization](semester-2/cloud-systems-engineering/) | → | [ZSR 03 Public cloud basics](semester-2/distributed-systems-management/) | hypervisors under the virtual machines of a public cloud |
| [KSCH 02 Containers](semester-2/cloud-systems-engineering/) | → | [ZSR 08 Container orchestration](semester-2/distributed-systems-management/) | containers, then orchestrating them across a cluster |
| [KSCH 06 Remote hardware management](semester-2/cloud-systems-engineering/) | → | [ZSR 01 SNMP and network management](semester-2/distributed-systems-management/) | out-of-band hardware management alongside SNMP |
| [AROZ 09 Resource management and load balancing](semester-1/distributed-algorithms/) | → | [SRDS 05 Cluster resource managers](semester-2/large-scale-distributed-systems/) | load balancing and process scheduling, as cluster resource managers do it *(card)* |
| [SRDS 05 Cluster resource managers](semester-2/large-scale-distributed-systems/) | → | [ZSR 08 Container orchestration](semester-2/distributed-systems-management/) | YARN and Mesos allocation; Kubernetes scheduling |
| [KSCH 03 Cloud service models](semester-2/cloud-systems-engineering/) | → | [PSR 06 Serverless architectures](semester-3/distributed-systems-design/) | IaaS, PaaS and SaaS; serverless as the far end of PaaS |
| [ZSR 04 Configuration management](semester-2/distributed-systems-management/) | → | [PSR 07 CI/CD and infrastructure as code](semester-3/distributed-systems-design/) | configuration management, then immutable infrastructure as code |
| [ZSR 06 Monitoring and time series](semester-2/distributed-systems-management/) | → | [PSR 05 Observability](semester-3/distributed-systems-design/) | metrics and time-series monitoring, one part of observability |
| [ZSR 07 Log monitoring](semester-2/distributed-systems-management/) | → | [PSR 05 Observability](semester-3/distributed-systems-design/) | centralised logs, one part of observability |
| [ZSR 08 Container orchestration](semester-2/distributed-systems-management/) | → | [PSR 01 Cloud architecture and microservices](semester-3/distributed-systems-design/) | Kubernetes as the platform microservices run on |
| [ZSR 09 Service mesh](semester-2/distributed-systems-management/) | → | [PSR 01 Cloud architecture and microservices](semester-3/distributed-systems-design/) | service mesh: managing traffic between microservices |
| [ZSR 05 Autoscaling and self-healing](semester-2/distributed-systems-management/) | → | [PSR 02 High availability](semester-3/distributed-systems-design/) | autoscaling and self-healing as high-availability mechanisms |
| [PSIEC 02 Interface configuration](semester-1/network-programming/02-interface-configuration/) | → | [KSCH 02 Containers](semester-2/cloud-systems-engineering/) | interfaces configured with ioctl and netlink; container runtimes create them (veth pairs) in each network namespace |

<!-- map:thread:infra:end -->

### Security: mechanisms and management

Security mechanisms from semester 1, managed as risk, policy and audit in semester 3.

<!-- map:thread:security:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

```mermaid
flowchart LR
  subgraph BSR["BSR · Distributed Systems Security"]
    BSR_01["01 Access-control models"]
    BSR_02["02 Sandboxing and system hardening"]
    BSR_04["04 Distributed authentication"]
    BSR_05["05 VPNs: IPsec and OpenVPN"]
    BSR_06["06 Firewalls, IDS and IPS"]
    BSR_08["08 Web services and SOA security"]
    BSR_09["09 Vulnerability assessment"]
    BSR_10["10 Security monitoring"]
  end
  subgraph MBP["MBP · Safety-Oriented Programming"]
    MBP_11["11 Safety through types: OCaml"]
  end
  subgraph TI["TI · Internet Technologies for Distributed Processing"]
    TI_04["04 SOA, SOAP and WSDL"]
    TI_05["05 REST and resource-oriented design"]
  end
  subgraph ZSK["ZSK · System Administration"]
    ZSK_04["04 LDAP directories"]
    ZSK_06["06 Samba and Windows integration"]
  end
  subgraph KSCH["KSCH · Construction of Cloud Computing Systems"]
    KSCH_02["02 Containers"]
  end
  subgraph SWN["SWN · High-Reliability Systems"]
    SWN_01["01 Dependability concepts"]
  end
  subgraph ZSR["ZSR · Distributed Systems Management"]
    ZSR_07["07 Log monitoring"]
  end
  subgraph PSR["PSR · Distributed Systems Design"]
    PSR_07["07 CI/CD and infrastructure as code"]
  end
  subgraph ZBIT["ZBIT · IT Systems Security Management"]
    ZBIT_01["01 Standards and evaluation criteria"]
    ZBIT_02["02 Threats and vulnerabilities"]
    ZBIT_03["03 Risk management"]
    ZBIT_04["04 Security policy"]
    ZBIT_05["05 Security audit"]
    ZBIT_06["06 Penetration testing"]
    ZBIT_07["07 Designing an ISMS"]
  end
  ZSK_04 --> BSR_04
  TI_04 --> BSR_08
  TI_05 --> BSR_08
  MBP_11 --> BSR_09
  BSR_02 <--> KSCH_02
  BSR_01 --> ZBIT_01
  BSR_01 --> ZBIT_04
  BSR_05 --> ZBIT_03
  BSR_06 --> ZBIT_03
  BSR_09 --> ZBIT_06
  BSR_10 --> ZBIT_07
  SWN_01 <--> ZBIT_03
  BSR_10 <--> ZSR_07
  ZBIT_05 <--> PSR_07
  ZSK_06 --> BSR_04
  BSR_09 --> ZBIT_02
```

| From | | To | What |
|---|---|---|---|
| [ZSK 04 LDAP directories](semester-1/systems-administration/) | → | [BSR 04 Distributed authentication](semester-1/distributed-systems-security/) | LDAP and Active Directory, the directory behind Kerberos authentication |
| [TI 04 SOA, SOAP and WSDL](semester-1/internet-technologies/) | → | [BSR 08 Web services and SOA security](semester-1/distributed-systems-security/) | SOAP and WS-* services, and how they are secured |
| [TI 05 REST and resource-oriented design](semester-1/internet-technologies/05-rest-and-resource-oriented-design/) | → | [BSR 08 Web services and SOA security](semester-1/distributed-systems-security/) | REST services, and how they are secured |
| [MBP 11 Safety through types: OCaml](semester-1/secure-programming/11-safety-through-types-ocaml/) | → | [BSR 09 Vulnerability assessment](semester-1/distributed-systems-security/) | memory and type safety remove whole classes of vulnerabilities |
| [BSR 02 Sandboxing and system hardening](semester-1/distributed-systems-security/) | ↔ | [KSCH 02 Containers](semester-2/cloud-systems-engineering/) | namespaces and cgroups: isolation for security and for resource sharing |
| [BSR 01 Access-control models](semester-1/distributed-systems-security/) | → | [ZBIT 01 Standards and evaluation criteria](semester-3/it-security-management/) | DAC and MAC, the models TCSEC classes are defined by *(card)* |
| [BSR 01 Access-control models](semester-1/distributed-systems-security/) | → | [ZBIT 04 Security policy](semester-3/it-security-management/) | access-control models written down as policy rules *(card)* |
| [BSR 05 VPNs: IPsec and OpenVPN](semester-1/distributed-systems-security/) | → | [ZBIT 03 Risk management](semester-3/it-security-management/) | VPNs among the controls that risk management selects *(card)* |
| [BSR 06 Firewalls, IDS and IPS](semester-1/distributed-systems-security/) | → | [ZBIT 03 Risk management](semester-3/it-security-management/) | firewalls and IDS among the controls that risk management selects *(card)* |
| [BSR 09 Vulnerability assessment](semester-1/distributed-systems-security/) | → | [ZBIT 06 Penetration testing](semester-3/it-security-management/) | vulnerability-assessment tools inside a penetration-testing method *(card)* |
| [BSR 10 Security monitoring](semester-1/distributed-systems-security/) | → | [ZBIT 07 Designing an ISMS](semester-3/it-security-management/) | security monitoring feeds incident response in an ISMS *(card)* |
| [SWN 01 Dependability concepts](semester-2/dependable-systems/) | ↔ | [ZBIT 03 Risk management](semester-3/it-security-management/) | one taxonomy: availability, integrity and confidentiality as dependability attributes |
| [BSR 10 Security monitoring](semester-1/distributed-systems-security/) | ↔ | [ZSR 07 Log monitoring](semester-2/distributed-systems-management/) | central logs, for security monitoring and for operations |
| [ZBIT 05 Security audit](semester-3/it-security-management/) | ↔ | [PSR 07 CI/CD and infrastructure as code](semester-3/distributed-systems-design/) | auditing changes to infrastructure |
| [ZSK 06 Samba and Windows integration](semester-1/systems-administration/) | → | [BSR 04 Distributed authentication](semester-1/distributed-systems-security/) | a Samba domain controller is Kerberos and LDAP presented as Active Directory |
| [BSR 09 Vulnerability assessment](semester-1/distributed-systems-security/) | → | [ZBIT 02 Threats and vulnerabilities](semester-3/it-security-management/) | weaknesses found by a vulnerability assessment feed the threat and vulnerability analysis of risk management |

<!-- map:thread:security:end -->

## Adjacent topics

Topics that appear on no card but connect two course topics.

<!-- map:adjacent:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

| Topic | Between | What |
|---|---|---|
| Raft and Paxos | [SWN 04 Consensus](semester-2/dependable-systems/04-consensus/) ↔ [ZSR 08 Container orchestration](semester-2/distributed-systems-management/) | consensus in practice: etcd, the store behind Kubernetes, runs Raft. Lamport's Paxos paper is on the MBP reading list |
| Sagas | [RBD 06 Atomic commit: 2PC and 3PC](semester-2/distributed-databases/06-atomic-commit/) ↔ [PSR 01 Cloud architecture and microservices](semester-3/distributed-systems-design/) | long-running transactions across services without 2PC, undone by compensating steps |
| Distributed tracing | [AROZ 06 Physical and logical clocks](semester-1/distributed-algorithms/06-physical-and-logical-clocks/) ↔ [PSR 05 Observability](semester-3/distributed-systems-design/) | following one request across services by its causal history |
| eBPF | [PSIEC 03 Packet sockets](semester-1/network-programming/03-packet-sockets/) ↔ [BSR 06 Firewalls, IDS and IPS](semester-1/distributed-systems-security/), [ZSR 06 Monitoring and time series](semester-2/distributed-systems-management/) | the BPF filters on packet sockets grew into an in-kernel runtime for filtering and observability |
| QUIC and HTTP/3 | [PSIEC 07 SCTP](semester-1/network-programming/07-sctp/) ↔ [TI 05 REST and resource-oriented design](semester-1/internet-technologies/05-rest-and-resource-oriented-design/) | several streams without head-of-line blocking, the problem SCTP addressed, now over UDP under HTTP |
| Stream processing | [SRDS 06 Distributed file systems and queues](semester-2/large-scale-distributed-systems/), [SRDS 09 Big data architectures](semester-2/large-scale-distributed-systems/) ↔ [PSR 06 Serverless architectures](semester-3/distributed-systems-design/) | event time, windows and watermarks on top of distributed logs |
| TLA+ | [MBP 04 Static analysis and model checking](semester-1/secure-programming/04-static-analysis-and-model-checking/) ↔ [AROZ 07 Distributed mutual exclusion](semester-1/distributed-algorithms/07-distributed-mutual-exclusion/), [SWN 04 Consensus](semester-2/dependable-systems/04-consensus/), [RBD 06 Atomic commit: 2PC and 3PC](semester-2/distributed-databases/06-atomic-commit/) | model checking applied to protocol specifications instead of code; SWN 04 and RBD 06 check Paxos and 2PC with TLC |
| mTLS and zero trust | [BSR 04 Distributed authentication](semester-1/distributed-systems-security/) ↔ [ZSR 09 Service mesh](semester-2/distributed-systems-management/) | service identity and mutual authentication, enforced by the mesh |
| Consensus number | [MBP 06 Linearizability](semester-1/secure-programming/06-linearizability/) ↔ [SWN 04 Consensus](semester-2/dependable-systems/04-consensus/) | Herlihy's wait-free hierarchy: compare-and-swap solves consensus for any number of threads, read-write registers cannot, the shared-memory side of FLP |

<!-- map:adjacent:end -->

## Rebuilding

The generated blocks, here and in the course and topic READMEs, come from [tools/edges.tsv](tools/edges.tsv) and
[tools/adjacent.tsv](tools/adjacent.tsv):

```sh
python -I tools/connections.py                  # rewrite the generated blocks
python -I tools/connections.py --check          # report stale blocks and invalid links
python -I tools/connections.py --html map.html  # interactive version of this map
```
