# Project: a distributed monitor

> Part of [Distributed Processing Tools](../) · mutual exclusion and condition variables for processes that share no memory: a central coordinator and the Suzuki-Kasami token

## Why it matters

A monitor is easy when threads share memory and a kernel. Between processes on different machines
there is no shared lock, no shared queue and no way to sleep on someone else's condition variable.
Building one shows what a lock service has to provide, and why real systems (Chubby, ZooKeeper,
etcd) look the way they do.

## Core ideas

A process uses the monitor as it would a `threading.Condition`:

```python
with monitor:                                  # enter() ... exit()
    while not monitor.state["items"]:
        monitor.wait("not_empty")              # release, sleep, re-acquire
    item = monitor.state["items"].pop(0)
    monitor.signal("not_full")
```

With no shared memory, the protected data has to travel: `monitor.state` is a JSON dict that
arrives with the permission to enter and leaves with it. Condition variables have Mesa semantics:
`signal` makes one waiter eligible to enter again, the signaller keeps running, and the woken process
re-checks its condition in a loop.

Two implementations share the interface in `monitor.py`.

**Central coordinator** (`central.py`). One process keeps the state, the queue of processes
waiting to enter, and one queue per condition variable. Every entry costs three messages (ENTER,
GRANT, EXIT). The coordinator uses a `ROUTER` socket and each process a `DEALER`, so the coordinator
can answer a request later. A process blocked in `enter()` simply waits for its GRANT and never polls.
The coordinator is a single point of failure, and every entry passes through it.

**Token (Suzuki-Kasami)** (`token_monitor.py`). One token exists and whoever holds it may enter. The
token carries the state, the condition queues, the queue of processes it goes to next, and `LN[j]`,
the number of the last request of process j that has been served. Each process keeps `RN[j]`, the
highest request number it has seen from j.

- To enter without the token, process i increments `RN[i]` and sends `REQUEST(i, RN[i])` to all
  others.
- An idle holder passes the token on as soon as `RN[j] = LN[j] + 1`, that is, when j has a request
  not yet served.
- On exit, the holder sets `LN[i] = RN[i]`, appends every process with an unserved request to the
  token's queue, and sends the token to the head of the queue.
- `wait(c)` puts the caller on the token's queue for `c` and releases the token. `signal(c)` moves
  the first waiter of `c` to the token's queue, so it gets the token after the signaller.

```mermaid
sequenceDiagram
    participant P0 as Process 0 (holds token)
    participant P1 as Process 1
    participant P2 as Process 2
    P1->>P0: REQUEST(1, RN=1)
    P1->>P2: REQUEST(1, RN=1)
    Note over P0: inside the monitor
    Note over P0: exit: LN[0]=RN[0], queue += [1]
    P0->>P1: TOKEN(state, LN, queue, conditions)
    Note over P1: inside the monitor
```

An entry costs no messages if the token is already here, and N messages (N - 1 requests and the
token) if it is not. No process is special, but a lost token or a crashed holder stops everyone.

A background thread receives messages, so an idle holder answers requests while the application does
something else. In CPython that thread needs the GIL. A process that holds the token and re-enters in
a tight loop gives it no chance to run, so the requests wait unread until the loop ends.

## Results

`make experiment` runs `experiment.py`. Every active process enters 200 times with nothing to do
inside, and all processes start together. Measured on an AMD Ryzen 7 8840HS (16 logical CPUs), in
Docker on WSL 2, with Python 3.13.5:

| Processes | Active | Monitor | Messages per entry | Entries per second |
|---|---|---|---|---|
| 2 | 2 | central | 3.00 | 1,813 |
| 2 | 2 | token | 1.55 | 2,879 |
| 4 | 4 | central | 3.00 | 1,551 |
| 4 | 4 | token | 3.96 | 2,784 |
| 8 | 8 | central | 3.00 | 1,686 |
| 8 | 8 | token | 7.97 | 1,835 |
| 8 | 1 | central | 3.00 | 1,276 |
| 8 | 1 | token | 0.00 | 9,720 |

- Under contention the token costs N messages per entry, the coordinator always 3. The token still
  keeps up because its requests go out in parallel and no single process handles every message.
- With one active process, the token never moves and entries cost no messages.
- These rows yield the CPU once between entries (`time.sleep(0)`). Without that yield the token
  stayed with process 0 until it had finished all 200 entries: at N = 2 it moved 0.01 times per
  entry, and at N = 8 it cost 7.00 messages per entry instead of 8 (0 for process 0's entries, 8
  for everyone else's).

## Hands-on

| File | What it is |
|---|---|
| `monitor.py` | the interface: `enter`, `exit`, `wait`, `signal`, `broadcast`, `state` |
| `central.py` | the coordinator (`serve`) and its client (`CentralMonitor`) |
| `token_monitor.py` | `TokenMonitor`, the Suzuki-Kasami version |
| `bounded_buffer.py` | `put` and `get` on top of either monitor |
| `cluster.py` | starts N processes on one monitor and collects their results |
| `workloads.py` | what those processes run: a counter, producers and consumers, a broadcast |
| `test_monitor.py` | mutual exclusion, no lost updates, the bounded buffer, broadcast, for both |
| `experiment.py` | the table above |

```bash
pip install -r requirements.txt
make test
make experiment
```

The mutual-exclusion test records when each process enters and leaves. On Linux,
`time.monotonic()` is one clock for all processes, so any overlap between two critical sections is
a violation.

## Check yourself

1. In `central.py`, what happens if a process crashes between ENTER and EXIT? Sketch a lease-based
   fix, and say what the coordinator must do with the state the crashed process held.
2. Why is `RN[j] = LN[j] + 1` the right test for an unserved request, and not `RN[j] > LN[j]`? What
   would go wrong with stale requests?
3. A waiting process has no request outstanding. Why must `signal` put it on the token's queue
   rather than letting it send a new request?
4. Make the token version fair without relying on the caller to yield: the holder should serve
   requests that have already arrived before it re-enters.

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Builds on [AROZ 07 Distributed mutual exclusion](../../distributed-algorithms/07-distributed-mutual-exclusion/): distributed mutual exclusion, implemented in the distributed monitor

<!-- connections:end -->

## Further reading

- I. Suzuki, T. Kasami, *A Distributed Mutual Exclusion Algorithm*, ACM TOCS 3(4), 1985
- M. Burrows, *The Chubby Lock Service for Loosely-Coupled Distributed Systems*, OSDI 2006
- C. A. R. Hoare, *Monitors: An Operating System Structuring Concept*, CACM, 1974
