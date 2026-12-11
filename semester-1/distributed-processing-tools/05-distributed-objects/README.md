# Distributed objects

> Part of [Distributed Processing Tools](../) · Java RMI: a remote counter and a remote bounded buffer

## Why it matters

RPC calls procedures; distributed objects call methods on objects that live elsewhere, and can pass
references to other remote objects around. The remote buffer combines this with the monitor from
[02-java-concurrency](../02-java-concurrency/): synchronization now happens across machines.

## Core ideas

- A **remote interface** extends `java.rmi.Remote`; every method declares `RemoteException`,
  because any call can fail in transit.
- The server exports an object and binds its stub in the **RMI registry** under a name; clients
  look the name up and get a stub that forwards calls.
- Arguments that are `Remote` are passed by reference (as stubs); everything else must be
  `Serializable` and is passed by value.
- RMI runs each incoming call on its own thread, so the server object must be thread-safe. The
  remote buffer uses `synchronized` and `wait`/`notifyAll` exactly as the local one does.

## Hands-on

| Path | What it shows |
|---|---|
| `rmi-counter/` | the `Counter` remote interface, `CounterServer` (creates its own registry) and `CounterClient` |
| `rmi-buffer/` | `RemoteBuffer`, a monitor-based bounded buffer exported by `BufferServer`; `Producers` and `Consumers` call it from several threads |

```bash
make
java -cp build/counter CounterServer 1099 &
java -cp build/counter CounterClient localhost 1099 increment 5
java -cp build/counter CounterClient localhost 1099          # interactive: + N, - N, value, quit

java -cp build/buffer BufferServer 1199 5 &                    # port, capacity
java -cp build/buffer Consumers localhost 1199 3 100 &         # threads, items per thread
java -cp build/buffer Producers localhost 1199 3 100
make test
```

The servers keep the registry and the exported object in static fields. Otherwise both are garbage
once `main` returns, and clients fail with `NoSuchObjectException`.

## Check yourself

1. Compare the remote counter with [04-remote-procedure-call](../04-remote-procedure-call/). What does
   the object-oriented version add?
2. A consumer blocks in `get()` on an empty remote buffer. What is it holding on the server, and
   what happens if the consumer process dies?
3. Why must every remote method declare `RemoteException`?

## Further reading

- The Java RMI specification (docs.oracle.com)
- J. Waldo et al., *A Note on Distributed Computing*, 1994
