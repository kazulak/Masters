# libpcap and libnet

> Part of [Network Programming](../) · portable capture and packet construction

## Why it matters

Packet sockets are Linux-only and make you parse and build every header yourself. libpcap (capture,
the library under tcpdump and Wireshark) and libnet (injection) do the portable, tedious parts.

## Core ideas

- libpcap: `pcap_create` → `pcap_set_*` (promiscuous mode, snap length, timeout) →
  `pcap_activate` → `pcap_loop` with a callback per packet. Filters are written in tcpdump syntax
  and compiled to BPF with `pcap_compile`.
- libnet builds packets layer by layer, from the top down (`libnet_autobuild_arp`, then
  `libnet_autobuild_ethernet`) and computes lengths and checksums.
- Together they make a request-reply tool: inject with libnet, capture the answer with libpcap and
  match it to the request.

## Hands-on

| File | What it does |
|---|---|
| `pcap_protocol_stats.c` | captures traffic and counts ARP, IP, ICMP, UDP and TCP packets |
| `arping.c` | `./arping <if> <target-ip>`: sends ARP requests and times the replies |

```bash
sudo apt install libpcap-dev libnet1-dev
gcc -Wall pcap_protocol_stats.c -o stats -lpcap
gcc -Wall arping.c -o arping -lpcap -lnet
sudo ./arping eth0 192.168.1.1
```

## Check yourself

1. Why do you have to set a capture timeout, and what happens with 0?
2. How does `arping` know which captured frame answers which request?
3. Write a tcpdump filter that captures only ARP replies.

## Further reading

- `man pcap`, `man pcap-filter`
- The libnet documentation and samples (github.com/libnet/libnet)
