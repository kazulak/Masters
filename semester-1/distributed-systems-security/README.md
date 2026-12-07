# Distributed Systems Security

> Bezpieczeństwo systemów rozproszonych (BSR) · semester 1 · 4 ECTS · 15 h lecture, 45 h lab

## What it covers

Practical security of networked systems: who may access what (access-control models), how to contain a process (sandboxing, containers, AppArmor, SELinux), how to authenticate across machines (Kerberos, Active Directory, RADIUS), and how to protect and watch the network itself (DNSSEC, VPNs, firewalls, IDS/IPS). Most of the course is hands-on lab work.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | Access-control models | DAC, MAC, RBAC, ABAC and capabilities; where each one shows up in real systems |
| 02 | Sandboxing and system hardening | chroot, containers, Windows AppContainers, AppArmor, SELinux |
| 03 | DNSSEC | chain of trust, zone signing, what DNSSEC does and does not protect |
| 04 | Distributed authentication | Kerberos tickets, Active Directory, RADIUS |
| 05 | VPNs: IPsec and OpenVPN | tunnel vs transport mode, IKE, cross-platform setups (Linux, Windows, Cisco IOS) |
| 06 | Firewalls, IDS and IPS | next-generation firewalls, Snort and Suricata, ModSecurity as an application-layer gateway |
| 07 | DDoS protection | attack classes and mitigation layers |
| 08 | Web services and SOA security | securing service-oriented systems, policy conflicts |
| 09 | Vulnerability assessment | Kali Linux, Burp Suite, assessing OS and application weaknesses |
| 10 | Security monitoring | event collection, correlation and response |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

Nothing from this course is in the repository yet.

## Related

- [IT Systems Security Management (ZBIT)](../../semester-3/it-security-management/): the management and policy side of the same problems

## Resources

- W. Stallings, *Cryptography and Network Security: Principles and Practice*, 7th ed., Pearson, 2016
- A. Hoffman, *Web Application Security*, O'Reilly, 2020
- C. Fry, M. Nystrom, *Security Monitoring*, O'Reilly, 2009

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code BSR.
