# Network Programming

> Programowanie sieciowe (PSIEC) · semester 1 · 4 ECTS · 30 h lecture, 30 h lab

## What it covers

Socket programming on Linux below the usual TCP/UDP level: configuring interfaces with ioctl, sending and capturing raw Ethernet frames, libpcap and libnet, routing tables through netlink, raw IP, SCTP and IPv6. It ends with concurrent server architectures, multicast, libcurl and an introduction to SDN with OpenFlow and Mininet.

## Topics

| # | Topic | Key ideas |
|---|---|---|
| 01 | [Sockets refresher](01-sockets-refresher/) | TCP and UDP sockets, name resolution with getaddrinfo |
| 02 | [Interface configuration](02-interface-configuration/) | ioctl SIOCGIF*/SIOCSIF*, getifaddrs, interface flags |
| 03 | [Packet sockets](03-packet-sockets/) | PF_PACKET, building and filtering Ethernet frames |
| 04 | [libpcap and libnet](04-libpcap-and-libnet/) | capturing traffic, crafting packets, an arping |
| 05 | [Routing tables and netlink](05-routing-tables-and-netlink/) | SIOCADDRT, rtnetlink messages |
| 06 | [Raw IP sockets](06-raw-ip-sockets/) | ICMP echo by hand, a custom IP protocol number |
| 07 | [SCTP](07-sctp/) | associations, multi-streaming, tuning RTO and heartbeats |
| 08 | IPv6 and dual-stack servers | IPv6 sockets, IPv4-mapped addresses, dual servers |
| 09 | Concurrent server architectures | select, poll, epoll; process and thread pools; SO_REUSEPORT; detecting dead peers |
| 10 | Broadcast and multicast | SO_BROADCAST, IP_ADD_MEMBERSHIP, multicast scopes |
| 11 | Application protocols with libcurl | HTTP and friends from C |
| 12 | SDN and OpenFlow | controllers, flow tables, experiments in Mininet |

Linked topics have a folder with notes or code.

## Related

- [Distributed Systems Security (BSR)](../distributed-systems-security/): firewalls and IDS sit on the same packets
- [Distributed Systems Management (ZSR)](../../semester-2/distributed-systems-management/): SDN from the management side

## Resources

- W. R. Stevens, B. Fenner, A. M. Rudoff, *UNIX Network Programming, Vol. 1: The Sockets Networking API*
- A. S. Tanenbaum, *Computer Networks*, Pearson
- M. Kerrisk, *The Linux Programming Interface*, chapters 56-61 (sockets)
- `man 7 packet`, `man 7 raw`, `man 7 netlink`, `man 7 sctp`

The official syllabus card is in the [programme catalogue](https://put.poznan.pl/karty-ects/2025_2026/Informatyka/stacjonarne/studia%20drugiego%20stopnia) under *Systemy rozproszone i chmurowe*, course code PSIEC.
