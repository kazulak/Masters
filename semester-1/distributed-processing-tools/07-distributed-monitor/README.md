# Project: a distributed monitor

> Part of [Distributed Processing Tools](../) · mutual exclusion and condition variables for processes that share no memory

## Why it matters

A monitor is easy when threads share memory and a kernel. Between processes on different machines
there is no shared lock, no shared queue and no way to sleep on someone else's condition variable.
Building one shows what a lock service has to provide, and why real systems (Chubby, ZooKeeper,
etcd) look the way they do.

## Core ideas

The project uses a **central coordinator**: one server owns the state of every named monitor, and
clients ask it for permission.

- The server keeps, per monitor: the current owner, an entry queue, and one queue per condition.
- Because the server is single-threaded and uses `REP`, it handles one request at a time, so each
  operation is atomic without further locking.
- `wait(cond)` releases the monitor and moves the caller to the condition queue; `signal` moves one
  waiter back to the entry queue; `broadcast` moves all of them.
- `REQ`/`REP` cannot push a message to a waiting client, so a blocked client **polls**
  (`CHECK_GRANT`, `CHECK_AWAKENED`) until the server says it may proceed. The poll interval trades
  latency against server load.

```mermaid
sequenceDiagram
    participant P as Producer
    participant S as Monitor server
    participant C as Consumer
    C->>S: ENTER buffer
    S-->>C: granted
    C->>S: WAIT not_empty
    S-->>C: waiting
    P->>S: ENTER buffer
    S-->>P: granted
    P->>S: SIGNAL not_empty
    P->>S: EXIT
    C->>S: CHECK_AWAKENED
    S-->>C: awakened, monitor granted
```

The weak points are deliberate topics for later: the coordinator is a single point of failure, and
a client that crashes while holding the monitor blocks everyone. Leases, and replicating the
coordinator with consensus, are the standard fixes; see
[High-Reliability Systems](../../../semester-2/dependable-systems/).

## Hands-on

The code is in [`zmq-monitor/`](zmq-monitor/), with a detailed README in Polish.

| Path | What it is |
|---|---|
| `zmq-monitor/monitor_server.py` | the coordinator (`REP` on port 5555) |
| `zmq-monitor/monitor_client.py` | `DistributedMonitor`, an API modelled on `threading.Condition` |
| `zmq-monitor/bounded_buffer.py`, `producer_consumer.py` | the bounded buffer built on it |
| `zmq-monitor/performance_test.py`, `local_vs_distributed.py` | cost of the distributed version |
| `zmq-monitor/steps/` | the two warm-up steps: ZeroMQ basics and REQ-REP |

```bash
pip install pyzmq
cd zmq-monitor
python monitor_server.py &
python producer_consumer.py
```

## Check yourself

1. What happens if a client crashes between `ENTER` and `EXIT`? Sketch a lease-based fix.
2. Why does the client poll instead of waiting for a message? Which ZeroMQ pattern would remove
   polling?
3. Is entry to the monitor FIFO-fair? Where in the server is that decided?

## Further reading

- M. Burrows, *The Chubby Lock Service for Loosely-Coupled Distributed Systems*, OSDI 2006
- C. A. R. Hoare, *Monitors: An Operating System Structuring Concept*, CACM, 1974
