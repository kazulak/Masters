# Masters

Notes and code for the MSc in Computer Science (*magister inżynier*), specialisation
**Distributed and Cloud Systems**, at Poznań University of Technology.

Each technical course has a folder whose README lists its topics, based on the syllabus.
A topic gets a numbered folder (`NN-<topic>/`) with a README and any code that goes with it.

How the courses connect: [MAP.md](MAP.md). The ideas that matter most across courses: [CORE-IDEAS.md](CORE-IDEAS.md).
Both as a website, with the interactive map: [kazulak.github.io/Masters](https://kazulak.github.io/Masters/).

The thesis is in a separate repository: [masters-thesis](https://github.com/kazulak/masters-thesis).

## Courses

| Semester | Course | Topics |
|---|---|---|
| 1 | [Distributed Algorithms](semester-1/distributed-algorithms/) | broadcast, consistency models, clocks, mutual exclusion, deadlock detection |
| 1 | [Distributed Systems Security](semester-1/distributed-systems-security/) | access control, sandboxing, Kerberos, VPNs, IDS/IPS |
| 1 | [Safety-Oriented Programming](semester-1/secure-programming/) | monitors, race detection, linearizability, memory models, CRDTs |
| 1 | [Distributed Processing Tools](semester-1/distributed-processing-tools/) | threads, RPC, RMI, ZeroMQ, RabbitMQ, Ada |
| 1 | [Network Programming](semester-1/network-programming/) | packet and raw sockets, libpcap, netlink, SCTP, SDN |
| 1 | [Internet Technologies](semester-1/internet-technologies/) | HTML5 APIs, WebSocket, SOAP, REST |
| 1 | [System Administration](semester-1/systems-administration/) | file systems, packaging, backup, LDAP, NFS |
| 2 | [Construction of Cloud Computing Systems](semester-2/cloud-systems-engineering/) | virtualization, containers, storage networks, Ceph |
| 2 | [Distributed Databases](semester-2/distributed-databases/) | fragmentation, distributed queries and transactions, 2PC/3PC, replication |
| 2 | [Large Scale Distributed Systems](semester-2/large-scale-distributed-systems/) | Dynamo, Cassandra, Spark, DHTs, BitTorrent |
| 2 | [High-Reliability Systems](semester-2/dependable-systems/) | checkpointing, consensus, Byzantine agreement, self-stabilization |
| 2 | [Distributed Systems Management](semester-2/distributed-systems-management/) | SNMP, monitoring, configuration management, Kubernetes |
| 3 | [Distributed Systems Design](semester-3/distributed-systems-design/) | microservices, HA and DR, observability, CI/CD |
| 3 | [IT Systems Security Management](semester-3/it-security-management/) | standards, risk, policy, audit, penetration testing |

Outside the programme: [extracurricular/](extracurricular/).

## Hands-on code

Topics with code. Each folder's README says how to build and run it, and what to break on purpose.

The language follows the topic. Python is used where the idea is an algorithm (lockset detection, CRDT merges, protocol simulations). Real concurrency is shown in languages that expose it: C11 atomics and ThreadSanitizer, Rust with loom, OpenCilk, Java, Go, Erlang. Laws and protocols are also checked with QuickCheck properties and TLA+ models.

| Course | Topics with code | Languages |
|---|---|---|
| [AROZ](semester-1/distributed-algorithms/) | [06 clocks](semester-1/distributed-algorithms/06-physical-and-logical-clocks/), [07 mutual exclusion](semester-1/distributed-algorithms/07-distributed-mutual-exclusion/) | Python |
| [MBP](semester-1/secure-programming/) | 01 to 11, all eleven | C, C#, Python, Java, Haskell, Rust, Go, Erlang, OCaml, OpenCilk |
| [NPR](semester-1/distributed-processing-tools/) | 01 to 10, and the [failure-semantics project](semester-1/distributed-processing-tools/projects/failure-semantics/) | C, C++, Java, Python, Ada |
| [PSIEC](semester-1/network-programming/) | 01 to 08, 10, 11 | C |
| [TI](semester-1/internet-technologies/) | [03 WebSocket](semester-1/internet-technologies/03-websocket/), [05 REST](semester-1/internet-technologies/05-rest-and-resource-oriented-design/) | Python, JavaScript |
| [SWN](semester-2/dependable-systems/) | [04 consensus](semester-2/dependable-systems/04-consensus/), [08 self-stabilization](semester-2/dependable-systems/08-self-stabilization/) | Python, TLA+ |
| [RBD](semester-2/distributed-databases/) | [06 atomic commit](semester-2/distributed-databases/06-atomic-commit/) | Python, TLA+ |
| [PSR](semester-3/distributed-systems-design/) | [08 Book AI Library](semester-3/distributed-systems-design/08-project-book-ai-library/) | Python |

### Concurrency models side by side

The concurrency topics of NPR and MBP solve related problems with different models:

| Model | Topic | Language |
|---|---|---|
| Spinlocks and barriers on atomics | [MBP 01](semester-1/secure-programming/01-low-level-synchronization/) | C, Python with and without the GIL |
| Monitors and condition variables | [NPR 01](semester-1/distributed-processing-tools/01-posix-threads-and-monitors/), [MBP 02](semester-1/secure-programming/02-monitors-and-read-write-locks/), [NPR 02](semester-1/distributed-processing-tools/02-java-concurrency/) | C, C#, Java |
| Protected objects and rendezvous | [NPR 10](semester-1/distributed-processing-tools/10-ada-concurrency/) | Ada |
| Transactional memory | [MBP 05](semester-1/secure-programming/05-transactional-memory/) | Java, Haskell |
| Lock-free data structures | [MBP 06](semester-1/secure-programming/06-linearizability/) | Java, C, Rust |
| Fork-join and work stealing | [MBP 08](semester-1/secure-programming/08-fork-join-parallelism/) | Java, Go, OpenCilk |
| Actors and message passing | [MBP 10](semester-1/secure-programming/10-actors-and-message-passing/) | Erlang, Go, Java |
| Immutable data | [MBP 11](semester-1/secure-programming/11-safety-through-types-ocaml/) | OCaml |
| Monitors across processes | [NPR 07](semester-1/distributed-processing-tools/07-distributed-monitor/) | Python |

Finding concurrency bugs: [MBP 03](semester-1/secure-programming/03-dynamic-race-detection/) detects races at run time (Eraser in Python, ThreadSanitizer in C),
[MBP 04](semester-1/secure-programming/04-static-analysis-and-model-checking/) explores every interleaving (a toy model checker, and loom on real Rust code), and
[MBP 07](semester-1/secure-programming/07-memory-models/) shows reorderings the hardware really makes (litmus tests).

## Layout

```text
MAP.md                 how the courses connect
CORE-IDEAS.md          the ideas that recur across courses
tools/                 edges.tsv (the links), connections.py (renders them), site.py (the website), linkcheck.py
semester-N/<course>/
├── README.md          course overview, topics, connections, resources
└── NN-<topic>/
    ├── README.md      the topic
    └── code
```

Templates: [course](templates/course-README.md), [topic](templates/topic-README.md).

## Running and CI

Courses with code build and test in one command. Run `make image test` in
[Distributed Processing Tools](semester-1/distributed-processing-tools/) or
[Network Programming](semester-1/network-programming/): each runs in its own Docker image. The other
projects document their commands in their READMEs (`python -m pytest`, `dotnet test`).

GitHub Actions runs on every pull request:

| Workflow | What it checks |
|---|---|
| `repo` | connection blocks are up to date (`tools/connections.py --check`), relative links resolve (`tools/linkcheck.py`), no large files, build outputs or copies |
| `npr`, `psiec` | every topic's tests, in the course image (only when that course changes) |
| `ti`, `mbp` | the Internet Technologies and Safety-Oriented Programming tests |
| `book-ai-library` | the semester-3 project: unit, PostgreSQL, Docker, Compose, browser and Bicep checks |

## Licence

Code: [MIT](LICENSE). Written material: [CC BY 4.0](LICENSE-CONTENT).
Files with their own copyright header keep it.
