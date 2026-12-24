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

## Check yourself

1. Remove `process_flag(trap_exit, true)` from `account_sup` and run the tests. Which fail, and why does
   the supervisor die along with the first crashing child?
2. Make `account:call/2` take whatever message arrives first instead of the one tagged with its
   reference. Which test breaks, and what could go wrong in a real client?
3. A crash loses the deposits made since the start. Where could the balance live so that a restart
   keeps it, and what new failure would that bring back?
4. Why does `account:call/2` monitor the server instead of linking to it?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Feeds into [ZSR 05 Autoscaling and self-healing](../../../semester-2/distributed-systems-management/): let-it-crash supervision, the idea behind restart policies

<!-- connections:end -->

## Further reading

- J. Armstrong, *The Development of Erlang*, ICFP 1997
- J. Armstrong, *Making Reliable Distributed Systems in the Presence of Software Errors*, PhD thesis, KTH, 2003
- C. Hewitt, P. Bishop, R. Steiger, *A Universal Modular ACTOR Formalism for Artificial Intelligence*, IJCAI 1973
- [Erlang reference manual: processes](https://www.erlang.org/doc/system/ref_man_processes.html) and the
  [OTP design principles](https://www.erlang.org/doc/system/design_principles.html)
