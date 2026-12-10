# Remote procedure call

> Part of [Distributed Processing Tools](../) · a remote counter in Sun RPC and in gRPC

## Why it matters

RPC makes a call to another machine look like a local function call. The interesting part is where
the illusion breaks: the network can lose the request, the reply, or the server, and the caller
cannot tell which.

## Core ideas

- **Stubs:** the client stub marshals the arguments and sends them; the server skeleton unmarshals
  them and calls the real procedure. Both are generated from an interface description.
- **Failure semantics:** *maybe*, *at-least-once* (retry until a reply arrives) and *at-most-once*
  (the server filters duplicate requests). Exactly-once is not achievable in general.
- **Idempotency:** a procedure that can safely run twice (`set(x)`) works with at-least-once; one
  that cannot (`increment()`) needs at-most-once or a request ID.
- **Stateless services** are easier to recover: the server can restart without losing anything the
  client relies on.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>S: increment() [req 1]
    S-->>C: reply lost
    Note over C: timeout, retry
    C->>S: increment() [req 1]
    Note over S: at-least-once: counter += 1 again<br/>at-most-once: return cached reply
    S-->>C: value
```

## Hands-on

| Path | What it shows |
|---|---|
| `sun-rpc/` | `licznik.x` interface, generated stubs, client and server; build with `make -f Makefile.licznik` |
| `grpc/` | `licznik.proto`, C++ client and server; build with `make` (needs `protobuf` and `grpc++` via pkg-config) |

Start the server, then run the client against it. Kill the server mid-run and restart it to see the
failure semantics.

## Check yourself

1. Is the remote counter's increment idempotent? What does that mean for retries?
2. Which failure semantics does Sun RPC over UDP give you? And over TCP?
3. Why does gRPC use HTTP/2 underneath?

## Further reading

- A. D. Birrell, B. J. Nelson, *Implementing Remote Procedure Calls*, ACM TOCS, 1984
- RFC 5531, *RPC: Remote Procedure Call Protocol Specification Version 2*
- gRPC documentation (grpc.io)
