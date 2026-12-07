# Masters

A learning guide built around my Master's programme in Computer Science (*magister inżynier*),
specialisation **Distributed and Cloud Systems**, at Poznań University of Technology (2025–2026).

This is not an archive of submitted coursework. The programme is the map: every technical course
has a folder with its topics laid out as a learning path. Some topics already have notes and code,
and the rest are what I plan to learn or refresh. Coursework I did during the semester lives inside
the topic it belongs to, with a README that explains it.

The thesis has its own repository: [masters-thesis](https://github.com/kazulak/masters-thesis).

## The programme

| Semester | Course | What it is about |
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
| 2 | [Scientific and Technical Writing](semester-2/scientific-writing/) | papers, citations, LaTeX |
| 3 | [Distributed Systems Design](semester-3/distributed-systems-design/) | microservices, HA and DR, observability, CI/CD |
| 3 | [IT Systems Security Management](semester-3/it-security-management/) | standards, risk, policy, audit, pentesting |

Each semester also has an overview: [semester 1](semester-1/), [semester 2](semester-2/), [semester 3](semester-3/).
Outside the programme: [extracurricular/](extracurricular/) (quantum computing with Qiskit, from the GHOST student group).

**Where to start:** [ROADMAP.md](ROADMAP.md) lists what I'm working on next.

## How it is organised

```text
semester-N/
├── README.md                     courses of the semester
└── <course>/
    ├── README.md                 what the course covers, the learning path, resources
    └── NN-<topic>/
        ├── README.md             the lesson: explanation, diagrams, exercises
        └── code, notebooks, or a project subfolder
```

- **A topic is the unit.** Its README teaches the topic; code sits next to it. The numbers give a
  suggested order, taken from the syllabus.
- **Topics appear when they have content.** A course README lists all its topics; the ones without a
  folder yet are plain text in the table.
- **Each topic lives in one place.** When courses overlap (consensus, 2PC, consistency models), the
  others link to it.
- **Templates:** [templates/course-README.md](templates/course-README.md) and
  [templates/topic-README.md](templates/topic-README.md).

## Conventions

- Notes are written in my own words and cite their sources. Lecture slides, syllabus PDFs and
  copied tutorials are not committed.
- New material is written in English. A few older project READMEs are still in Polish.
- Work in progress starts in `scratch/`, which git ignores, and moves into a topic when it is ready.
- Lab files that came from the course staff keep their original copyright header.

## Licence

Code is under the [MIT licence](LICENSE). Written material (READMEs, other Markdown, and the prose
in notebooks) is under [CC BY 4.0](LICENSE-CONTENT). Files with their own copyright header keep it.
