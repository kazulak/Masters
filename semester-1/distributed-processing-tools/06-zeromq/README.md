# ZeroMQ messaging patterns

> Part of [Distributed Processing Tools](../) · REQ-REP, PUB-SUB and PUSH-PULL in C, without a broker

## Why it matters

ZeroMQ looks like a socket library but behaves like a small messaging system: it queues, reconnects
and fans messages in and out for you. The patterns it names (request-reply, publish-subscribe,
pipeline) are the vocabulary of every message-based system, and this is the transport used by the
[distributed monitor](../07-distributed-monitor/).

## Core ideas

| Pattern | Sockets | Behaviour |
|---|---|---|
| Request-reply | `REQ` ↔ `REP` | strict lock-step: send, receive, send, receive |
| Publish-subscribe | `PUB` → `SUB` | one-way fan-out; subscribers filter by prefix (`ZMQ_SUBSCRIBE`) |
| Pipeline | `PUSH` → `PULL` | fan-out of work to whoever is free; fan-in of results |

- Messages are discrete frames, not a byte stream: no length prefixes to write yourself.
- Either side may `bind` or `connect`; the stable end usually binds. Connecting before the peer is
  up is fine, because ZeroMQ retries in the background.
- **Slow joiner:** a `SUB` that connects after the `PUB` started misses earlier messages.
- `REQ` breaks if a reply never comes (it cannot send again); that is why reliable request-reply
  needs timeouts and recreating the socket (the "Lazy Pirate" pattern).

## Hands-on

| File | Role |
|---|---|
| `server.c` | three processes: `REP` on 5610 (echoes each request), `PUB` on 6010 (a tick every 200 ms), `PULL` on 6015 (prints what it receives) |
| `client.c` | a client for any of them: `rep`, `sub` or `push`, with a 2-second receive timeout |

```bash
make            # needs libzmq (apt install libzmq3-dev)
./server &
./client rep tcp://localhost:5610 3
./client sub tcp://localhost:6010 3
./client push tcp://localhost:6015 3
make test
```

## Check yourself

1. Start the `SUB` client after the server has been publishing for a while. What is missing?
2. Kill the server while a `REQ` client waits for a reply, then restart it. Does the client
   recover? Why not?
3. Which pattern would you use to spread image-processing jobs over ten workers?

## Further reading

- P. Hintjens, *ZeroMQ Guide* (zguide.zeromq.org), chapters 1-4
- `man zmq_socket`
