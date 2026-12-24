---------------------------- MODULE AtomicCommit ----------------------------
(* What atomic commit means, with no protocol at all: each resource manager  *)
(* (RM) moves from working to a decision, and a step may commit only when    *)
(* every RM has voted (is prepared or committed), abort only when nobody has *)
(* committed. TwoPC.tla is checked to implement this spec.                   *)
CONSTANT RM
VARIABLE rmState

TypeOK == rmState \in [RM -> {"working", "prepared", "committed", "aborted"}]

Init == rmState = [r \in RM |-> "working"]

Prepare(r) ==
  /\ rmState[r] = "working"
  /\ rmState' = [rmState EXCEPT ![r] = "prepared"]

Commit(r) ==
  /\ rmState[r] = "prepared"
  /\ \A s \in RM : rmState[s] \in {"prepared", "committed"}
  /\ rmState' = [rmState EXCEPT ![r] = "committed"]

Abort(r) ==
  /\ rmState[r] \in {"working", "prepared"}
  /\ \A s \in RM : rmState[s] # "committed"
  /\ rmState' = [rmState EXCEPT ![r] = "aborted"]

Next == \E r \in RM : Prepare(r) \/ Commit(r) \/ Abort(r)

Spec == Init /\ [][Next]_rmState

Consistent ==
  \A r1, r2 \in RM : ~(rmState[r1] = "aborted" /\ rmState[r2] = "committed")
=============================================================================
