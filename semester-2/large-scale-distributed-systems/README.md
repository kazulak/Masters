# Large Scale Distributed Systems

> Systemy rozproszone dużej skali (SRDS) · semester 2 · 5 ECTS · 30 h lecture, 30 h lab

## What it covers

Systems that run on thousands of machines: NoSQL stores (Dynamo, BigTable, Cassandra), batch and stream processing with Spark, cluster resource managers, peer-to-peer overlays and DHTs, BitTorrent, and blockchains. Labs were about Cassandra: data modelling, consistency levels and behaviour under failures.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | Big data: the landscape | what makes a system large-scale; sources and processing styles |
| 02 | NoSQL internals | Dynamo (partitioning, replication, versioning, membership), BigTable, HBase |
| 03 | Cassandra in practice | data modelling, consistency levels, lightweight transactions, failures |
| 04 | Spark and RDDs | lineage, transformations and actions, fault tolerance |
| 05 | Cluster resource managers | YARN and Mesos: architecture and allocation |
| 06 | Distributed file systems and queues | HDFS-style storage, Kafka-style logs |
| 07 | Peer-to-peer systems and DHTs | structured vs unstructured overlays, Chord, Kademlia, gossip-based peer sampling |
| 08 | BitTorrent | trackers, PEX, DHT, magnet links |
| 09 | Big data architectures | batch vs stream, lambda and kappa, industry examples |
| 10 | Blockchain | the basic idea, smart contracts on Ethereum |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

Nothing from this course is in the repository yet.

## Related

- [Distributed Databases (RBD)](../distributed-databases/): the classical theory under NoSQL
- [Distributed Algorithms (AROZ), topic 02](../../semester-1/distributed-algorithms/): gossip and epidemic broadcast

## Resources

- G. DeCandia et al., *Dynamo: Amazon's Highly Available Key-value Store*, SOSP 2007
- F. Chang et al., *Bigtable: A Distributed Storage System for Structured Data*, OSDI 2006
- M. Zaharia et al., *Resilient Distributed Datasets*, NSDI 2012
- P. Sadalage, M. Fowler, *NoSQL Distilled*, Addison-Wesley, 2013
- R. Steinmetz, K. Wehrle, *Peer-to-Peer Systems and Applications*, Springer, 2005
- M. Jelasity et al., *Gossip-based Peer Sampling*, ACM TOCS 25(3), 2007

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code SRDS.
