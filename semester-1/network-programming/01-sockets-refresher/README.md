# Sockets refresher

> Part of [Network Programming](../) · the BSD socket API for TCP, and name resolution done properly

## Why it matters

Everything else in this course (raw sockets, packet sockets, SCTP) reuses the same calls with
different arguments. Before going below TCP, the normal path should be automatic.

## Core ideas

```mermaid
sequenceDiagram
    participant S as Server
    participant C as Client
    Note over S: socket → bind → listen
    C->>S: connect (SYN, SYN-ACK, ACK)
    Note over S: accept returns a new socket
    C->>S: write
    S-->>C: read / write
    C->>S: close (FIN)
```

- A listening socket only accepts; each `accept` returns a **new** socket for that connection.
- TCP is a byte stream: one `write` can arrive as several `read`s, and the reverse. Framing
  (length prefixes or delimiters) is the application's job.
- `gethostbyname` is IPv4-only and obsolete. `getaddrinfo` returns a list of candidate addresses
  (IPv4 and IPv6, several records); the correct client tries them in order until one connects.

## Hands-on

| File | What it does |
|---|---|
| `tcp_forwarder.c` | listens on port 1234, reads one message per connection and forwards it to `<host> <port>` |
| `getaddrinfo_client.c` | protocol-independent client: resolves `<host> <service>` and tries each address |

```bash
gcc -Wall tcp_forwarder.c -o tcp_forwarder && ./tcp_forwarder localhost 5000
gcc -Wall getaddrinfo_client.c -o client && ./client localhost 1234
```

## Check yourself

1. `tcp_forwarder` calls `read` once. When does that lose data, and how would you fix it?
2. Why does `getaddrinfo` return a list instead of one address?
3. What does `SO_REUSEADDR` change when you restart a server quickly?

## Further reading

- W. R. Stevens et al., *UNIX Network Programming, Vol. 1*, chapters 4-5 and 11
- B. Hall, *Beej's Guide to Network Programming* (beej.us/guide/bgnet)
