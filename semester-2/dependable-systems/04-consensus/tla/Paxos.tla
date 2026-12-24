------------------------------- MODULE Paxos -------------------------------
(* Single-decree Paxos, the same protocol as ../paxos.py, for exhaustive     *)
(* model checking with TLC.                                                  *)
(*                                                                           *)
(* The network is a set of messages that only grows. A message in the set   *)
(* may be received any number of times, in any order, or never: that models *)
(* delay, reordering, duplication and loss at once. Acceptors keep          *)
(* promised/accepted on stable storage, so a crashed acceptor is just one   *)
(* that takes no steps for a while and needs no action of its own.          *)
(*                                                                           *)
(* Proposers are not variables. Each ballot belongs to one proposer (in     *)
(* paxos.py ballot = round * n_proposers + index), so "the proposer of      *)
(* ballot b" is identified by b and its state is read off the messages.     *)
EXTENDS Integers, FiniteSets, TLC

CONSTANTS Acceptor,        \* e.g. {a1, a2, a3}
          Value,           \* e.g. {v0, v1}
          MaxBallot,       \* ballots are 1..MaxBallot; 0 means "nothing promised yet"
          None,            \* a model value: "no accepted proposal"
          IgnoreAccepted   \* TRUE = the broken proposer of paxos.py (ignore_accepted)

Ballot == 1..MaxBallot

\* Any two majorities intersect. paxos.py: majority = n_acceptors // 2 + 1.
Majority == {Q \in SUBSET Acceptor : 2 * Cardinality(Q) > Cardinality(Acceptor)}

Proposal == [ballot : Ballot, value : Value]

Message ==
       [kind : {"prepare"},  ballot : Ballot]
  \cup [kind : {"promise"},  src : Acceptor, ballot : Ballot,
        accepted : Proposal \cup {None}]
  \cup [kind : {"accept"},   ballot : Ballot, value : Value]
  \cup [kind : {"accepted"}, src : Acceptor, ballot : Ballot, value : Value]

VARIABLES promised,   \* Acceptor.promised: highest ballot promised
          accepted,   \* Acceptor.accepted: last accepted proposal, or None
          msgs        \* Paxos.net, except that nothing is ever removed

vars == <<promised, accepted, msgs>>

TypeOK ==
  /\ promised \in [Acceptor -> 0..MaxBallot]
  /\ accepted \in [Acceptor -> Proposal \cup {None}]
  /\ msgs \subseteq Message

Init ==
  /\ promised = [a \in Acceptor |-> 0]
  /\ accepted = [a \in Acceptor |-> None]
  /\ msgs = {}

Send(m) == msgs' = msgs \cup {m}

(* Phase 1a. Paxos.start / Proposer.new_ballot: send prepare(b) to all.     *)
Prepare(b) ==
  /\ Send([kind |-> "prepare", ballot |-> b])
  /\ UNCHANGED <<promised, accepted>>

(* Phase 1b. Paxos.deliver, kind "prepare": promise not to accept a lower    *)
(* ballot and report the last accepted proposal (stable storage).           *)
Promise(a) ==
  \E m \in msgs :
    /\ m.kind = "prepare"
    /\ m.ballot >= promised[a]
    /\ promised' = [promised EXCEPT ![a] = m.ballot]
    /\ Send([kind |-> "promise", src |-> a, ballot |-> m.ballot,
             accepted |-> accepted[a]])
    /\ UNCHANGED accepted

(* The value the proposer of ballot b may send, given promises S from a     *)
(* majority: the value of the highest-ballot proposal reported, or, if no   *)
(* one reported anything, any value ("its own value").                      *)
(* This is the `max(reported)[1]` line of Proposer.on_promise.              *)
SafeValue(S, v) ==
  LET reported == {m.accepted : m \in S} \ {None}
  IN  \/ reported = {}
      \/ \E p \in reported : /\ p.value = v
                             /\ \A q \in reported : q.ballot <= p.ballot

(* Phase 2a. Proposer.on_promise: once a majority promised, send accept(b, v)*)
(* once (sent_accept).                                                      *)
Accept(b, v) ==
  /\ ~ \E m \in msgs : m.kind = "accept" /\ m.ballot = b
  /\ \E Q \in Majority :
       LET S == {m \in msgs : m.kind = "promise" /\ m.ballot = b /\ m.src \in Q}
       IN  /\ \A a \in Q : \E m \in S : m.src = a
           /\ IgnoreAccepted \/ SafeValue(S, v)   \* the broken variant skips the rule
  /\ Send([kind |-> "accept", ballot |-> b, value |-> v])
  /\ UNCHANGED <<promised, accepted>>

(* Phase 2b. Paxos.deliver, kind "accept": vote unless a higher ballot was  *)
(* promised, and tell the learners.                                         *)
Accepted(a) ==
  \E m \in msgs :
    /\ m.kind = "accept"
    /\ m.ballot >= promised[a]
    /\ promised' = [promised EXCEPT ![a] = m.ballot]
    /\ accepted' = [accepted EXCEPT ![a] = [ballot |-> m.ballot, value |-> m.value]]
    /\ Send([kind |-> "accepted", src |-> a, ballot |-> m.ballot, value |-> m.value])

Next ==
  \/ \E b \in Ballot : Prepare(b)
  \/ \E b \in Ballot, v \in Value : Accept(b, v)
  \/ \E a \in Acceptor : Promise(a) \/ Accepted(a)

Spec == Init /\ [][Next]_vars

(* Paxos.chosen: v is chosen once a majority accepted it at the same ballot. *)
(* The "accepted" messages are the ghost record of all votes.               *)
Chosen ==
  {v \in Value : \E b \in Ballot, Q \in Majority :
                   \A a \in Q : [kind |-> "accepted", src |-> a,
                                 ballot |-> b, value |-> v] \in msgs}

\* Paxos.safe: at most one value is ever chosen.
Agreement == Cardinality(Chosen) <= 1

\* Renaming acceptors or values maps reachable states to reachable states, and
\* TypeOK and Agreement do not care about names: TLC may check one state per class.
Symmetry == Permutations(Acceptor) \cup Permutations(Value)
=============================================================================
