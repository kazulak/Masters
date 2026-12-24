------------------------------- MODULE TwoPC -------------------------------
(* Two-phase commit: resource managers (RMs) and one transaction manager     *)
(* (TM). Messages are a set that only grows: a sent message stays available  *)
(* forever, so loss and reordering need no extra actions, and duplicates are *)
(* harmless because every receive action is guarded by the receiver's state. *)
EXTENDS Naturals, FiniteSets

CONSTANTS RM,          \* the resource managers (participants)
          Broken,      \* TRUE: the TM commits once a majority is prepared
          TMMayCrash   \* TRUE: the TM may crash at any point and never recover

VARIABLES rmState,     \* rmState[r]: working, prepared, committed or aborted
          tmState,     \* the TM's forced log: init, committed or aborted
          tmUp,        \* FALSE once the TM has crashed
          tmPrepared,  \* RMs whose Prepared message the TM has received
          msgs         \* every message ever sent

vars == <<rmState, tmState, tmUp, tmPrepared, msgs>>

Messages == [type : {"Prepared"}, rm : RM] \cup [type : {"Commit", "Abort"}]

TypeOK ==
  /\ rmState \in [RM -> {"working", "prepared", "committed", "aborted"}]
  /\ tmState \in {"init", "committed", "aborted"}
  /\ tmUp \in BOOLEAN
  /\ tmPrepared \subseteq RM
  /\ msgs \subseteq Messages

Init ==
  /\ rmState = [r \in RM |-> "working"]
  /\ tmState = "init"
  /\ tmUp = TRUE
  /\ tmPrepared = {}
  /\ msgs = {}

(* Correct rule: every RM voted yes. The broken one counts a majority.      *)
CanCommit ==
  IF Broken THEN 2 * Cardinality(tmPrepared) > Cardinality(RM)
            ELSE tmPrepared = RM

TMRcvPrepared(r) ==
  /\ tmUp /\ tmState = "init"
  /\ [type |-> "Prepared", rm |-> r] \in msgs
  /\ tmPrepared' = tmPrepared \cup {r}
  /\ UNCHANGED <<rmState, tmState, tmUp, msgs>>

(* Deciding and telling are separate steps: the TM forces its decision to   *)
(* the log first, and a crash in between leaves the decision unknown to all *)
(* RMs (the Python scenario "2PC crash, nobody told").                      *)
TMCommit ==
  /\ tmUp /\ tmState = "init" /\ CanCommit
  /\ tmState' = "committed"
  /\ UNCHANGED <<rmState, tmUp, tmPrepared, msgs>>

TMAbort ==                      \* e.g. after a timeout waiting for votes
  /\ tmUp /\ tmState = "init"
  /\ tmState' = "aborted"
  /\ UNCHANGED <<rmState, tmUp, tmPrepared, msgs>>

TMSendDecision ==
  LET m == [type |-> IF tmState = "committed" THEN "Commit" ELSE "Abort"]
  IN /\ tmUp /\ tmState # "init" /\ m \notin msgs
     /\ msgs' = msgs \cup {m}
     /\ UNCHANGED <<rmState, tmState, tmUp, tmPrepared>>

TMCrash ==
  /\ TMMayCrash /\ tmUp
  /\ tmUp' = FALSE
  /\ UNCHANGED <<rmState, tmState, tmPrepared, msgs>>

(* Voting yes gives up the right to abort alone: no action below lets a     *)
(* prepared RM abort without learning the outcome from someone.             *)
RMPrepare(r) ==
  /\ rmState[r] = "working"
  /\ rmState' = [rmState EXCEPT ![r] = "prepared"]
  /\ msgs' = msgs \cup {[type |-> "Prepared", rm |-> r]}
  /\ UNCHANGED <<tmState, tmUp, tmPrepared>>

RMChooseToAbort(r) ==           \* a no vote: allowed only before voting yes
  /\ rmState[r] = "working"
  /\ rmState' = [rmState EXCEPT ![r] = "aborted"]
  /\ UNCHANGED <<tmState, tmUp, tmPrepared, msgs>>

RMRcvDecision(r) ==
  /\ rmState[r] \in {"working", "prepared"}
  /\ \/ [type |-> "Commit"] \in msgs /\ rmState' = [rmState EXCEPT ![r] = "committed"]
     \/ [type |-> "Abort"] \in msgs /\ rmState' = [rmState EXCEPT ![r] = "aborted"]
  /\ UNCHANGED <<tmState, tmUp, tmPrepared, msgs>>

(* Cooperative termination: a prepared RM copies a peer that has decided.   *)
(* A working peer can always abort first, so it is covered too. If every    *)
(* live RM is prepared, no step here applies: that is the blocking case.    *)
RMAskPeer(r) ==
  /\ rmState[r] = "prepared"
  /\ \E s \in RM : /\ rmState[s] \in {"committed", "aborted"}
                   /\ rmState' = [rmState EXCEPT ![r] = rmState[s]]
  /\ UNCHANGED <<tmState, tmUp, tmPrepared, msgs>>

Next ==
  \/ TMCommit \/ TMAbort \/ TMSendDecision \/ TMCrash
  \/ \E r \in RM : \/ TMRcvPrepared(r) \/ RMPrepare(r) \/ RMChooseToAbort(r)
                   \/ RMRcvDecision(r) \/ RMAskPeer(r)

(* Weak fairness: a step that stays possible is eventually taken. It does   *)
(* not force a crash, and it cannot revive a crashed TM.                    *)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

Consistent ==
  \A r1, r2 \in RM : ~(rmState[r1] = "aborted" /\ rmState[r2] = "committed")

EveryPreparedRMDecides ==
  \A r \in RM : rmState[r] = "prepared" ~> rmState[r] \in {"committed", "aborted"}

(* Refinement: every 2PC behavior, seen through rmState only, is allowed by *)
(* the protocol-free spec.                                                  *)
AC == INSTANCE AtomicCommit
ImplementsAtomicCommit == AC!Spec
=============================================================================
