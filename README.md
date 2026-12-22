# Masters

Notes and code for the MSc in Computer Science (*magister inżynier*), specialisation
**Distributed and Cloud Systems**, at Poznań University of Technology.

Each technical course has a folder whose README lists its topics, based on the syllabus.
A topic gets a numbered folder (`NN-<topic>/`) with a README and any code that goes with it.

How the courses connect: [MAP.md](MAP.md).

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

## Layout

```text
MAP.md                 how the courses connect
tools/                 edges.tsv (the links), connections.py (renders them), linkcheck.py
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
