# Raw IP sockets

> Part of [Network Programming](../) · writing ICMP by hand and inventing an IP protocol

## Why it matters

Raw sockets sit one layer above packet sockets: the kernel still routes and builds the IP header,
but the protocol inside is yours. `ping` and `traceroute` are written this way.

## Core ideas

- `socket(AF_INET, SOCK_RAW, IPPROTO_ICMP)`: you write the ICMP header and payload, including the
  Internet checksum; the kernel adds the IP header.
- On receive, a raw socket gets the **whole IP datagram**, header included, for every packet of
  that protocol, so you must skip the header (`ihl * 4` bytes) and filter by ID.
- With `IP_HDRINCL` you write the IP header too.
- Any unassigned protocol number (the lab uses 222) can carry your own protocol directly over IP.

## Hands-on

| File | What it does |
|---|---|
| `ping.c` | `./ping <ip>`: ICMP echo requests with a PID-based ID, matching replies by sequence number |
| `raw_custom_protocol.c` | `./raw_custom_protocol <ip>`: sends and receives datagrams with IP protocol 222 |

```bash
gcc -Wall ping.c -o myping && sudo ./myping 1.1.1.1
```

## Check yourself

1. Why does `ping` put its PID in the ICMP identifier?
2. Compute the Internet checksum of a small header by hand. Why is it a one's-complement sum?
3. Will protocol-222 datagrams cross your home router? Why or why not?

## Further reading

- `man 7 raw`, `man 7 icmp`
- RFC 792 (ICMP), RFC 1071 (computing the Internet checksum)
