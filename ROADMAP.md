# Roadmap

What I want to learn, refresh or finish next. This is the guideline for the repository: pick an
item, work on it in `scratch/` or on a branch, and land it as a topic folder with a README.
Keep the list short; move finished items to the bottom section.

## Next

1. **Atomic commit, 2PC and 3PC.** Relearn why 2PC blocks and what 3PC assumes, then write it up
   with a small simulation.
   → [Distributed Databases, 06](semester-2/distributed-databases/)
2. **Book AI Library as an independent project.** Fix the open issues (password hashing, the
   workflow location, dead Azure URLs), then decide whether it moves to its own repository.
   → [Distributed Systems Design, 08](semester-3/distributed-systems-design/08-project-book-ai-library/)
3. **Clocks and broadcast.** Lamport and vector clocks, causal and total-order broadcast: the base
   for almost everything in semester 2.
   → [Distributed Algorithms, 02 and 06](semester-1/distributed-algorithms/)
4. **Consensus.** FLP, Paxos and Raft, with a runnable toy.
   → [High-Reliability Systems, 04](semester-2/dependable-systems/)

## Fixes to existing material

- Read-write locks: use `PulseAll`, check fairness, add xUnit tests.
  → [Safety-Oriented Programming, 02](semester-1/secure-programming/02-monitors-and-read-write-locks/)
- Distributed monitor: make the benchmark spawn-safe and add a `--poll-interval` option.
  → [Distributed Processing Tools, 07](semester-1/distributed-processing-tools/07-distributed-monitor/)
- GHOST notebooks: fix the barrier, re-run, add `requirements.txt`.
  → [extracurricular/ghost](extracurricular/ghost/)
- Re-run `fibonacci.ipynb` so its outputs match the code.
  → [Safety-Oriented Programming, 08](semester-1/secure-programming/08-fork-join-parallelism/)

## Later

- Redo the network programming project (a tool for setting Wi-Fi transmit power) from scratch; the old version was removed.
  → [Network Programming](semester-1/network-programming/)
- A pre-commit configuration: large files, secrets, build output.

## Done

- 2026-12: the repository restructured into this learning guide.
