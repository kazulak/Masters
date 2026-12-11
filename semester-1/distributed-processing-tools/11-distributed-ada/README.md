# Distributed Ada (Annex E)

> Part of [Distributed Processing Tools](../) · one Ada program split into partitions that call each other remotely

## Why it matters

RPC and RMI (topics 04 and 05) add distribution as a library: separate interface languages, stub
generators, a registry. Annex E of the Ada standard builds distribution into the language. A program
is written and type-checked as one program. Which parts run in which process is decided
afterwards, by configuration, and the compiler checks that the parts placed apart can communicate.

## Core ideas

- A distributed program is a set of **partitions**. Each partition is a set of library units
  running in its own address space, possibly on another machine. The assignment of units to
  partitions is outside the language: a tool reads a configuration file and builds one
  executable per partition.
- **Categorization pragmas** say what a library unit may be used for across partitions:

| Pragma | The unit | Corresponds to |
|---|---|---|
| `Pure` | has no state; copied into every partition that uses it | shared constants and types |
| `Remote_Types` | declares types whose values can be passed between partitions, including remote access-to-class-wide types | serializable types, remote object references |
| `Shared_Passive` | holds data shared by partitions on one node, with no tasks or active code | distributed shared memory |
| `Remote_Call_Interface` | exists in exactly one partition; other partitions call its subprograms remotely | an RPC server (topic 04) |

- A call to a remote subprogram is synchronous by default. A procedure with only `in` parameters
  can be marked `pragma Asynchronous`, and the caller then does not wait.
- An access value of a remote access-to-class-wide type refers to an object in another partition.
  Dispatching calls through it are remote method calls, as in Java RMI (topic 05).
- Exceptions propagate across partitions. When the communication itself fails, the caller gets
  `System.RPC.Communication_Error`.
- The calls travel over the **Partition Communication Subsystem** (`System.RPC`). The standard
  defines its interface, not its implementation.

## Hands-on

There is no code here. Building an Annex E program needs a PCS. GNAT's is PolyORB, which provides
the `po_gnatdist` configuration tool. PolyORB is not in Debian or Ubuntu and has to be built from
[its sources](https://github.com/AdaCore/PolyORB). Annex E maps onto the code in other topics:

| Annex E | Same idea in this course |
|---|---|
| Remote_Call_Interface package | the Sun RPC and gRPC counters in [04](../04-remote-procedure-call/) |
| remote access-to-class-wide type | the RMI counter and buffer in [05](../05-distributed-objects/) |
| protected objects inside a partition | [10](../10-ada-concurrency/) |

## Check yourself

1. An RCI package exists in one partition only. Which problem from topic 07 does that recreate,
   and what does a caller see when that partition dies?
2. Why may a `Shared_Passive` unit not contain tasks or protected objects with entries?
3. An RCI unit may depend only on `Pure`, `Shared_Passive`, `Remote_Types` and other RCI units.
   What would break if it could use an ordinary package with state?

## Further reading

- Ada 2022 Reference Manual, [Annex E: Distributed Systems](https://www.adaic.org/resources/add_content/standards/22rm/html/RM-E.html)
- J. Barnes, *Programming in Ada 2012*, Cambridge University Press, 2014
- L. Pautet, S. Tardieu, *GLADE: a Framework for Building Large Object-Oriented Real-Time Distributed Systems*, ISORC 2000
