# Distributed Systems Design

> Projektowanie systemów rozproszonych (PSR) · semester 3 · 4 ECTS · 20 h lecture, 30 h project

## What it covers

Designing cloud applications that survive failures and can be deployed repeatably: microservices vs monoliths, high availability, disaster recovery, geo-distribution, observability, serverless and CI/CD. The project builds one such application on a public cloud with immutable infrastructure, DR levels and the AWS Well-Architected Framework as the checklist.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | Cloud architecture and microservices | monolith vs microservices, service boundaries |
| 02 | High availability | redundancy, health checks, failure domains |
| 03 | Disaster recovery | backup and restore, pilot light, warm standby, multi-site; RPO and RTO |
| 04 | Geo-distributed applications | multi-region designs in public clouds |
| 05 | Observability | logs, metrics, traces |
| 06 | Serverless architectures | functions, events, fan-out and fan-in |
| 07 | CI/CD and infrastructure as code | immutable infrastructure, pipelines, auditing changes |
| 08 | [Project: Book AI Library](08-project-book-ai-library/) | microservices on Azure with a CI workflow |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

- The semester project, Book AI Library: Python microservices, a Streamlit front end and Bicep infrastructure on Azure: [08-project-book-ai-library](08-project-book-ai-library/).
- I want to grow it into an independent project; the open items are in [ROADMAP.md](../../ROADMAP.md).

## Related

- [Distributed Systems Management (ZSR)](../../semester-2/distributed-systems-management/): the operations side
- [High-Reliability Systems (SWN)](../../semester-2/dependable-systems/): the theory under HA and DR

## Resources

- B. Beyer, C. Jones, J. Petoff, N. R. Murphy (eds.), *Site Reliability Engineering*, O'Reilly, 2016 (free online)
- B. Beyer et al. (eds.), *The Site Reliability Workbook*, O'Reilly, 2018 (free online)
- S. Newman, *Building Microservices*, 2nd ed., O'Reilly, 2021
- AWS Well-Architected Framework (docs.aws.amazon.com/wellarchitected)

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code PSR.
