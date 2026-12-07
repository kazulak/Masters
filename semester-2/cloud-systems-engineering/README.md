# Construction of Cloud Computing Systems

> Konstrukcja systemów chmurowych (KSCH) · semester 2 · 5 ECTS · 15 h lecture, 45 h lab

## What it covers

What a cloud is built from: hypervisors and containers, the IaaS/PaaS/SaaS models, and the storage underneath (SAN, NAS, iSCSI, DRBD, cluster file systems, Ceph and GlusterFS), plus the out-of-band tools used to manage the hardware.

## Learning path

| # | Topic | Key ideas |
|---|---|---|
| 01 | Virtualization | hardware support, paravirtualization, memory and I/O virtualization, KVM, QEMU, libvirt |
| 02 | Containers | namespaces, cgroups, LXC, Docker, container migration |
| 03 | Cloud service models | IaaS, PaaS, SaaS, billing, private and hybrid clouds |
| 04 | Storage networks | RAID, SAN, NAS, iSCSI, multipath I/O, DRBD, OCFS2 |
| 05 | Scale-out storage | Ceph and GlusterFS: placement, partitioning, replication |
| 06 | Remote hardware management | IPMI, KVM-over-IP, Intel AMT |

Linked topics have material in this folder. The others are on the map but not written yet.

## Done during the semester

Nothing from this course is in the repository yet.

## Related

- [System Administration (ZSK)](../../semester-1/systems-administration/): file systems and NFS on a single machine
- [Distributed Systems Management (ZSR)](../distributed-systems-management/): orchestrating what this course builds

## Resources

- J. E. Smith, R. Nair, *Virtual Machines: Versatile Platforms for Systems and Processes*
- Ceph and GlusterFS architecture documentation
- System documentation and white papers (the card's own reading list)

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code KSCH.
