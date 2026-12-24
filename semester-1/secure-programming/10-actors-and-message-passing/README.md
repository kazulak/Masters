# Actors and message passing

> Part of [Safety-Oriented Programming](../) · Erlang processes that share nothing, talk by messages and are restarted by a supervisor when they crash

## Why it matters

Monitors and locks protect shared memory; actors remove the sharing. Each process owns its state and
changes it only in response to messages, one at a time, so there is no data race to prevent. Erlang was
built this way for telephone switches that must keep running while parts of them fail, and the same
ideas run WhatsApp, RabbitMQ and Akka, and shape restart policies in Kubernetes and systemd.

## Core ideas

- **A process is a function looping over its state.** `spawn` creates it, `Pid ! Msg` sends
  asynchronously (the message is copied into the receiver's mailbox), and `receive` takes the first
  message that matches a pattern. The state is the argument of the loop; nobody else can touch it.
- **Request/reply is built from two one-way messages.** The caller tags the request with a unique
  reference and waits *selectively* for a reply carrying that reference; unrelated messages stay in
  the mailbox. A monitor on the server turns "the server died" into a `'DOWN'` message, so the caller
  never waits forever.
- **Let it crash.** Expected outcomes (not enough money) are ordinary replies. Requests that make no
  sense match no clause and the process dies. The code stays free of defensive checks, and recovery
  lives in one place: the supervisor.
- **Links and trapped exits.** Linked processes die together. A process that traps exits receives a
  partner's death as an `{'EXIT', Pid, Reason}` message instead, which is all a supervisor needs: on
  an abnormal exit, start the child again from a known good initial state.
- **What restart does not fix.** State held only in the crashed process is lost (the account comes back
  with its initial balance), and a bug that crashes on every start just loops, which is why a
  supervisor gives up after too many restarts and escalates to its own supervisor.

```mermaid
sequenceDiagram
    participant C as client
    participant A as account (savings)
    participant S as account_sup
    C->>A: {call, C, Ref, {deposit, "ten"}}
    Note over A: no clause matches: crash
    A-->>C: {'DOWN', Ref, ..., function_clause}
    A-->>S: {'EXIT', A, function_clause}
    S->>A: spawn_link + register(savings), initial balance
    C->>A: {call, C, Ref2, balance}
    A-->>C: {Ref2, 100}
```

### The same thing with OTP

The hand-written code is what OTP's behaviours package. `gen_server` owns the loop, the reference
tagging and the timeout; the module keeps only the `handle` clauses. A `supervisor` reads child specs
and a restart intensity (at most `intensity` restarts in `period` seconds) instead of the counter used
here.

```erlang
handle_call({deposit, N}, _From, B) when is_integer(N), N > 0 -> {reply, ok, B + N};
handle_call(balance, _From, B) -> {reply, B, B}.

init([]) ->
    {ok, {#{strategy => one_for_one, intensity => 5, period => 10},
          [#{id => savings, start => {account, start_link, [100]}}]}}.
```

## Hands-on

| Path | What it is |
|---|---|
| `account/account.erl` | the account process: state in the loop, selective `receive`, request/reply with monitor references |
| `account/account_sup.erl` | a supervisor in plain Erlang: `trap_exit`, `spawn_link`, restart from the initial state, restart budget |
| `account/account_tests.erl` | eunit: a crash without supervision, the restart, an untouched sibling account, clients that keep working, giving up |
| `ring/ring.erl` | Armstrong's process ring in Erlang |
| `ring/go/` | the same ring with goroutines and unbuffered channels, plus a `go test` of the hop count |
| `ring/java/Ring.java` | the same ring with platform threads and virtual threads over `SynchronousQueue` |

Erlang/OTP 28 (any recent OTP works). From `account/`:

```bash
erlc -o /tmp *.erl
erl -noshell -pa /tmp -eval 'eunit:test(account_tests, [verbose]), halt().'
```

Without a local Erlang, run the same inside Docker:

```bash
docker run --rm -v "$PWD:/w" -w /w erlang:28 sh -c \
  "erlc -o /tmp *.erl && erl -noshell -pa /tmp -eval 'eunit:test(account_tests, [verbose]), halt().'"
```

The `=ERROR REPORT====` lines in the output are the crashes the tests cause on purpose.

To play in the shell (`erl -pa /tmp`):

```erlang
account_sup:start([{savings, 100}, {checking, 50}], 5).
account:deposit(savings, 20).        % ok
account:deposit(savings, -1).        % {error,{crashed,{function_clause,...}}}
account:balance(savings).            % 100: a fresh process
account:balance(checking).           % 50: never noticed
```

### Process ring: Erlang, Go and Java

Armstrong's exercise: start N processes in a ring, each knowing only the next one, and pass a token
around it M times (here M = 10, so N × 10 messages). It measures two costs that decide whether "one
process per connection, per account, per call" is affordable: creating a process and handing a message
to another one. Each program checks that the token arrives having made exactly N × M hops.

What differs between the three:

| | Erlang process | goroutine | Java platform thread | Java virtual thread |
|---|---|---|---|---|
| scheduled by | BEAM, one scheduler per core, preempted after a budget of reductions | Go runtime, M:N with work stealing | the OS kernel, 1:1 | the JVM, mounted on a small pool of carrier threads |
| initial memory | a few hundred words of heap and stack | a small stack (2 KB minimum) that grows | 1 MB stack reserved plus kernel structures | stack frames stored on the heap, grown as needed |
| a message is | copied into the receiver's private heap; send never blocks | a value passed through a channel; unbuffered send waits for the receiver | a reference handed over through `SynchronousQueue` | same as platform |
| memory shared? | no, by construction | possible (send a pointer); avoided by convention | yes, one heap; safety is the programmer's job | same as platform |

Only one process in the ring is runnable at any time, so this measures hand-off cost, not parallel
speed-up. Platform threads stop at 10 000: every one is a kernel thread, and Docker on the machine below
caps a container at 9 079 tasks (`/sys/fs/cgroup/pids.max`), hence `--pids-limit` in the command. Past
the limit, `Thread.start` fails with `OutOfMemoryError: unable to create native thread`.

From `ring/`:

```bash
docker run --rm -v "$PWD:/w" -w /w erlang:28 sh -c \
  "erlc -o /tmp ring.erl && erl -noshell -pa /tmp -eval 'ring:main([1000, 10000, 100000]), halt().'"
docker run --rm -v "$PWD/go:/w" -w /w golang:1.25 sh -c 'go test ./... && go run . 1000 10000 100000'
docker run --rm --pids-limit 20000 -v "$PWD/java:/w" -w /w eclipse-temurin:25-jdk java Ring.java 1000 10000 100000
```

One run on one machine (AMD Ryzen 7 8840HS, 8 cores / 16 threads, Docker in WSL2, Erlang/OTP 28,
Go 1.25.14, OpenJDK 25.0.5); expect the numbers to move by tens of percent between runs:

```text
erlang                  N   spawn ms     us/process   ns/message
erlang  process      1000        5.2           5.19        379.9
erlang  process     10000       44.5           4.45        574.3
erlang  process    100000     1015.2          10.15        517.7
go                        N   spawn ms     us/process   ns/message
go      goroutine      1000        2.6           2.62        137.6
go      goroutine     10000       22.9           2.29        986.1
go      goroutine    100000      346.5           3.46        709.9
java                      N   spawn ms     us/process   ns/message
java    platform       1000      195.2         195.17      45690.1
java    virtual        1000       29.2          29.23       3452.1
java    platform      10000     2795.4         279.54      46553.2
java    virtual       10000       70.3           7.03       1687.6
java    platform     100000    skipped (above PLATFORM_CAP)
java    virtual      100000      192.4           1.92       1219.9
```

Erlang processes, goroutines and (once warmed up, at large N) virtual threads cost a few microseconds
each to create. Erlang and Go hand a message over in 0.1 to 1 µs, virtual threads in 1 to 3.5 µs, and a
platform thread in about 45 µs in this setup: every hand-off wakes a sleeping kernel thread. The same program run natively on Windows with Java 24
(`java java/Ring.java 1000 10000 100000`) gave about 12 µs per hop and 70 to 110 µs per platform thread:
the cost of a kernel thread depends on the kernel and the container around it, the user-space
schedulers much less.

## Check yourself

1. Remove `process_flag(trap_exit, true)` from `account_sup` and run the tests. Which fail, and why does
   the supervisor die along with the first crashing child?
2. Make `account:call/2` take whatever message arrives first instead of the one tagged with its
   reference. Which test breaks, and what could go wrong in a real client?
3. A crash loses the deposits made since the start. Where could the balance live so that a restart
   keeps it, and what new failure would that bring back?
4. Why does `account:call/2` monitor the server instead of linking to it?
5. Run the Erlang ring with one scheduler (`erl +S 1 ...`) and the Go ring with `GOMAXPROCS=1`. Message time
   barely changes, or improves. Why is one core not slower for this program?
6. The Erlang ring never blocks a sender, the Go and Java rings always do. Change the Go channels to
   `make(chan int, 1)`: does the ring still work with N = 1, and what changes in the timings?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Feeds into [ZSR 05 Autoscaling and self-healing](../../../semester-2/distributed-systems-management/): let-it-crash supervision, the idea behind restart policies
- Shared with [TI 01 HTML5 web APIs](../../internet-technologies/): Web Workers share nothing and communicate only by messages, as actors do

<!-- connections:end -->

## Further reading

- J. Armstrong, *The Development of Erlang*, ICFP 1997
- J. Armstrong, *Making Reliable Distributed Systems in the Presence of Software Errors*, PhD thesis, KTH, 2003
- J. Armstrong, *Programming Erlang*, 2nd ed., Pragmatic Bookshelf, 2013 (the process-ring exercise)
- C. Hewitt, P. Bishop, R. Steiger, *A Universal Modular ACTOR Formalism for Artificial Intelligence*, IJCAI 1973
- [Erlang reference manual: processes](https://www.erlang.org/doc/system/ref_man_processes.html) and the
  [OTP design principles](https://www.erlang.org/doc/system/design_principles.html)
- [JEP 444: Virtual Threads](https://openjdk.org/jeps/444)
