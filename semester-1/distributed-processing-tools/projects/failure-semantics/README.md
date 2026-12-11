# Failure semantics of RPC

> A project of [Distributed Processing Tools](../../) · loses, duplicates and delays the messages of a real Sun RPC service and measures how often each call is executed

A call over a network can fail after the server has done the work. The client cannot tell a lost
request from a lost reply, so it has two choices. It can give up, and then the call ran once or
not at all (**at most once**). Or it can retry, and then the call may run more than once (**at
least once**). **Exactly once** needs the server to recognise a retry. This project measures all
three on Sun RPC, over UDP and TCP, with a proxy that injects the faults.

## Design

```mermaid
flowchart LR
    C[client] -->|ADD client, seq, 1| P[proxy.py<br/>seeded faults]
    P --> S[server]
    S -->|counter| P
    P --> C
    E[experiment.py] -.->|STATS, directly| S
```

- `ledger.x` defines `ADD(client, seq, amount)` and `STATS`. The pair `(client, seq)` is a request
  id: the client numbers its calls 1, 2, 3 and a retry repeats the number.
- `server.c` serves it over UDP and TCP, with two optional defences against duplicates:
  - `--xid-cache` turns on the RPC library's reply cache (`svc_dg_enablecache`). A retransmission
    carries the same transaction id (xid) as the original. The library answers it from the cache,
    and `ADD` never runs twice. This works only for UDP, and only while the same client handle
    retransmits.
  - `--dedup` keeps, per client, the last seq and its result. A repeated seq is answered from this
    table on any transport, including a retry over a new connection, which gets a new xid.
- `client.c` makes N calls. Over UDP the RPC library retransmits every 50 ms for up to 500 ms.
  Over TCP nothing is retransmitted; when the connection breaks, the call fails, and the client may
  retry on a new connection.
- `proxy.py` (asyncio) forwards UDP and TCP. Over UDP it drops, duplicates and delays single
  datagrams. TCP cannot lose one message and deliver the next, so there the proxy breaks the
  connection, either before forwarding a request or after forwarding it but before the reply.
  Every decision comes from one seeded generator.
- For measurement only, the server counts how many times each seq was executed.

## Results

`make experiment` prints this table: 300 calls per row, proxy seed 7. UDP loses 10% of requests
and 10% of replies, duplicates 5% of requests, and delays 10% of datagrams by up to 30 ms. TCP
loses 5% of requests and 5% of replies.

| Transport | Server | Client retries | Done | Failed | Applied | Twice | Never | Observed |
|---|---|---|---|---|---|---|---|---|
| UDP | plain | 0 | 300 | 0 | 372 | 61 | 0 | at least once |
| UDP | --xid-cache | 0 | 300 | 0 | 300 | 0 | 0 | exactly once |
| UDP | --dedup | 0 | 300 | 0 | 300 | 0 | 0 | exactly once |
| TCP | plain | 0 | 267 | 33 | 282 | 0 | 18 | at most once |
| TCP | plain | 3 | 300 | 0 | 317 | 17 | 0 | at least once |
| TCP | --dedup | 3 | 300 | 0 | 300 | 0 | 0 | exactly once |

*Done* means the client got a reply. *Applied* is the server's counter. *Twice* and *Never* count
the calls the server executed more than once and not at all.

- Over UDP the library's retransmissions make Sun RPC at-least-once by default. A lost reply or a
  duplicated request means one more increment, so the counter ended at 372 after 300 calls.
- Over TCP without retries, 33 calls failed. 18 of them had never reached the server, and 15 had
  been executed but their replies were lost. The client cannot tell which was which.
- Retrying those calls without deduplication executes the 17 calls whose reply was lost twice.
- With the request id and the table, every retry of an executed call is answered from the table.

Exactly once here assumes that the server does not crash. A table kept in memory is lost on a
restart, and then a retry runs again. Surviving that needs the table on stable storage, written
together with the effect of the call.

## Build and run

Needs libtirpc, rpcgen and Python 3 (no rpcbind: the server is not registered).

```bash
make
make test          # the semantics of each row, with 150 calls
make experiment    # the table above

./server 5900 --dedup &
python3 proxy.py 5901 5900 --lose-reply 0.2 &
./client 5901 tcp 100 3
./client 5900 stats
```

## Check yourself

1. Why does `--xid-cache` not help when the client retries over TCP?
2. `--dedup` keeps one entry per client. What must the client promise for that to be enough, and
   when can the server forget an entry?
3. Make the table survive a server restart. Which two writes must be atomic together?
4. gRPC and Java RMI run over TCP. Which row of the table do they give by default?

## Further reading

- A. D. Birrell, B. J. Nelson, *Implementing Remote Procedure Calls*, ACM TOCS 2(1), 1984
- R. Thurlow, *RPC: Remote Procedure Call Protocol Specification Version 2*, [RFC 5531](https://www.rfc-editor.org/rfc/rfc5531), 2009
- B. Liskov, *Distributed Programming in Argus*, CACM 31(3), 1988
