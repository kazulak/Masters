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
| `sctp_server.c` | `./sctp_server [PORT] [COUNT]`: a one-to-many (`SOCK_SEQPACKET`) echo server that answers on the stream each message came in on and reports associations coming up and going down |
| `sctp_client.c` | `./sctp_client HOST [PORT] [COUNT]`: a one-to-one (`SOCK_STREAM`) client that alternates between streams 0 and 1 |
| `sctp_common.h` | the options both set: 2 streams, a 2 s heartbeat, at most 2 s between retransmissions, `SCTP_RECVRCVINFO` for stream numbers and `SCTP_EVENT` for association changes |
| `test.sh` | four messages, each echoed on its own stream |

The kernel needs SCTP support. Containers cannot load modules, so on a Linux host without it run
`sudo modprobe sctp` first.

In the course container (`make shell`):

```bash
make
./sctp_server 5070 4 &
./sctp_client 127.0.0.1 5070 4
make test
```

## Check yourself

1. Show head-of-line blocking: drop packets with `tc netem` and compare one stream with two.
2. Which field of `struct sctp_rcvinfo` tells the receiver which stream a message came on, and
   what must the socket enable to get it?
3. Why do many networks and NATs still block SCTP?

## Further reading

- RFC 9260, *Stream Control Transmission Protocol*
- `man 7 sctp`
- W. R. Stevens et al., *UNIX Network Programming, Vol. 1*, chapters 9-10 and 23
