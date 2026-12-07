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
| `rmi-counter/` | `LicznikInterface`, `LicznikImpl`, a server that creates a registry and a client |
| `rmi-buffer/` | `IBuffer` and `Buffer` (the server, port 1099), with separate `Producer` and `Consumer` clients |

```bash
cd rmi-buffer && javac *.java
java Buffer &          # starts or reuses the registry on 1099
java Producer localhost &
java Consumer localhost
```

## Check yourself

1. Compare the remote counter with [04-remote-procedure-call](../04-remote-procedure-call/). What does
   the object-oriented version add?
2. A consumer blocks in `get()` on an empty remote buffer. What is it holding on the server, and
   what happens if the consumer process dies?
3. Why must every remote method declare `RemoteException`?

## Further reading

- The Java RMI specification (docs.oracle.com)
- J. Waldo et al., *A Note on Distributed Computing*, 1994
