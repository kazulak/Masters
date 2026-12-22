# IPv6 and dual-stack servers

> Part of [Network Programming](../) · serving IPv4 and IPv6 clients from one program

## Why it matters

Most networks now carry IPv4 and IPv6 side by side, and a server that listens on one family only
is unreachable for part of its clients. The socket API offers two ways to serve both, and they
behave differently in ways that show up in logs, access lists and address parsing.

## Core ideas

- IPv6 sockets use `struct sockaddr_in6` (`AF_INET6`); code that uses `getaddrinfo` and
  `struct sockaddr_storage` does not need to care which family it got.
- **One socket for both:** an `AF_INET6` socket bound to `::` with `IPV6_V6ONLY` off also accepts
  IPv4 connections, which appear as **IPv4-mapped** addresses `::ffff:a.b.c.d`
  (`IN6_IS_ADDR_V4MAPPED` tells them apart).
- **Two sockets:** an IPv6 socket with `IPV6_V6ONLY` on and an `AF_INET` socket on the same port,
  watched together with `poll`. Each family keeps its own address format.
- The default for `IPV6_V6ONLY` comes from `/proc/sys/net/ipv6/bindv6only` (0 on Linux, but other
  systems differ), so a portable server sets it explicitly.

```mermaid
flowchart LR
    C4[IPv4 client 127.0.0.1] -->|dual| S6["[::]:port, V6ONLY off"]
    C6[IPv6 client ::1] --> S6
    S6 --> A["sees ::ffff:127.0.0.1 and ::1"]
```

## Hands-on

| File | What it does |
|---|---|
| `dualstack_server.c` | `./dualstack_server PORT dual\|v6only\|two [COUNT]` tells each client the address it was seen from |
| `test.sh` | clients over `127.0.0.1` and `::1` against each mode |

The relay in [01](../01-sockets-refresher/) listens with one dual-stack socket and resolves its
upstream with `getaddrinfo`, so it works across families.

In the course container (`make shell` in the course folder):

```bash
make
./dualstack_server 5080 dual 2 &
bash -c 'cat </dev/tcp/127.0.0.1/5080; cat </dev/tcp/::1/5080'
make test
```

## Check yourself

1. A firewall rule allows `127.0.0.1` only. Which of the three modes lets an IPv4 client through
   it, and what address does the server log?
2. Why does binding the IPv4 socket in mode `two` fail if the IPv6 socket has `IPV6_V6ONLY` off?
3. Rewrite the server to use `getaddrinfo` with `AI_PASSIVE` and bind every address it returns.

## Further reading

- RFC 3493, *Basic Socket Interface Extensions for IPv6*
- RFC 4291, *IP Version 6 Addressing Architecture*, section 2.5.5 (IPv4-mapped addresses)
- W. R. Stevens et al., *UNIX Network Programming, Vol. 1*, chapter 12 (IPv4 and IPv6 interoperability)
