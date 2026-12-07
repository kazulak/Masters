# SCTP

> Part of [Network Programming](../) · associations, several streams in one connection, and tunable failure detection

## Why it matters

SCTP fixes two TCP problems: head-of-line blocking (one lost segment stalls everything) and a single
network path. It carries telephony signalling and WebRTC data channels, and it shows what a
transport protocol can offer beyond TCP and UDP.

## Core ideas

- An **association** can have several **streams**; ordering is kept within a stream only, so a loss
  on stream 0 does not delay stream 1.
- Messages keep their boundaries, as in UDP, but delivery is reliable, as in TCP.
- **Multi-homing:** an association can use several addresses per endpoint and fail over between
  them; heartbeats (`SCTP_PEER_ADDR_PARAMS`) and retransmission timeouts (`SCTP_RTOINFO`) decide
  how fast a path is declared dead.
- Two socket styles: one-to-one (`SOCK_STREAM`, like TCP) and one-to-many (`SOCK_SEQPACKET`, one
  socket for all associations).
- A four-way handshake with a cookie makes SYN-flood-style attacks harder.

## Hands-on

| File | What it does |
|---|---|
| `sctp_server.c` | one-to-many (`SOCK_SEQPACKET`) echo server with 2 streams, alternating replies between them |
| `sctp_client.c` | one-to-one client that tunes heartbeat and RTO and subscribes to SCTP events |

```bash
sudo apt install libsctp-dev
gcc -Wall sctp_server.c -o server -lsctp
gcc -Wall sctp_client.c -o client -lsctp
```

## Check yourself

1. Show head-of-line blocking: drop packets with `tc netem` and compare one stream with two.
2. Which `sctp_sndrcvinfo` field tells the receiver which stream a message came on?
3. Why do many networks and NATs still block SCTP?

## Further reading

- RFC 9260, *Stream Control Transmission Protocol*
- `man 7 sctp`
- W. R. Stevens et al., *UNIX Network Programming, Vol. 1*, chapters 9-10 and 23
