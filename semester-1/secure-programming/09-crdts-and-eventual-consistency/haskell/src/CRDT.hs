{-# LANGUAGE TypeFamilies #-}

-- | State-based CRDTs (Shapiro et al., 2011) as join-semilattices.
--
-- The class states the contract; the laws themselves (commutative, associative, idempotent
-- merge; inflationary updates) are not expressible in Haskell's types, so they live in
-- test/Laws.hs as QuickCheck properties. Same four types as ../crdts.py.
module CRDT
  ( Replica (..), CRDT (..)
  , GCounter, GOp (..)
  , PNCounter, PNOp (..)
  , LWWRegister, LWWOp (..)
  , ORSet, SetOp (..)
  ) where

import qualified Data.Map.Strict as M
import qualified Data.Set as S

-- | Three replicas are enough to show every interleaving problem and keep counterexamples short.
data Replica = A | B | C deriving (Eq, Ord, Show, Enum, Bounded)

class (Eq s, Show s) => CRDT s where
  type Op s
  type Value s
  initial :: s                          -- bottom of the lattice: every replica starts here
  update  :: Replica -> Op s -> s -> s  -- a local update at the given replica; must only go up
  merge   :: s -> s -> s                -- the join (least upper bound)
  leq     :: s -> s -> Bool             -- the partial order; must agree with merge
  value   :: s -> Value s               -- what the application reads

-- G-Counter --------------------------------------------------------------------------------

-- | Replica -> increments made at that replica. Zero entries are never stored, so derived
-- equality is equality of the lattice element.
newtype GCounter = GCounter (M.Map Replica Int) deriving (Eq, Show)

data GOp = Inc deriving (Eq, Show)

instance CRDT GCounter where
  type Op GCounter = GOp
  type Value GCounter = Int
  initial = GCounter M.empty
  -- Each replica only increments its own entry, so max of two entries is just the newer
  -- knowledge about that replica: nothing is counted twice.
  update r Inc (GCounter m) = GCounter (M.insertWith (+) r 1 m)
  merge (GCounter a) (GCounter b) = GCounter (M.unionWith max a b)
  leq (GCounter a) (GCounter b) = M.isSubmapOfBy (<=) a b
  value (GCounter m) = sum m

-- PN-Counter -------------------------------------------------------------------------------

-- | Two G-Counters: increments and decrements. A single map with +/- entries would let a
-- decrement move an entry down, and max would then discard it.
data PNCounter = PNCounter GCounter GCounter deriving (Eq, Show)

data PNOp = Incr | Decr deriving (Eq, Show)

instance CRDT PNCounter where
  type Op PNCounter = PNOp
  type Value PNCounter = Int
  initial = PNCounter initial initial
  update r Incr (PNCounter p n) = PNCounter (update r Inc p) n
  update r Decr (PNCounter p n) = PNCounter p (update r Inc n)
  merge (PNCounter p n) (PNCounter p' n') = PNCounter (merge p p') (merge n n')
  leq (PNCounter p n) (PNCounter p' n') = leq p p' && leq n n'
  value (PNCounter p n) = value p - value n

-- LWW-Register -----------------------------------------------------------------------------

-- | (Lamport time, writer) totally orders writes; a total order is a lattice with join = max.
-- Correct only if no two writes share a stamp, i.e. replica ids are unique.
data LWWRegister = LWW (Int, Replica) Int deriving (Eq, Show)

newtype LWWOp = Assign Int deriving (Eq, Show)

instance CRDT LWWRegister where
  type Op LWWRegister = LWWOp
  type Value LWWRegister = Int
  initial = LWW (0, minBound) 0
  -- The new time is one more than the largest this replica has seen, so a write made after
  -- observing another one wins over it.
  update r (Assign v) (LWW (t, _) _) = LWW (t + 1, r) v
  merge a@(LWW s _) b@(LWW s' _) = if s >= s' then a else b
  leq (LWW s _) (LWW s' _) = s <= s'
  value (LWW _ v) = v

-- OR-Set -----------------------------------------------------------------------------------

type Tag = (Replica, Int)

-- | Add-wins observed-remove set: (element, unique tag) pairs and tombstoned tags, both
-- grow-only; join = union of each. remove tombstones only the tags it has seen, so a
-- concurrent add (with a tag the remover never saw) survives.
data ORSet = ORSet (S.Set (Char, Tag)) (S.Set Tag) deriving (Eq, Show)

data SetOp = Add Char | Remove Char deriving (Eq, Show)

instance CRDT ORSet where
  type Op ORSet = SetOp
  type Value ORSet = S.Set Char
  initial = ORSet S.empty S.empty
  update r (Add e) (ORSet adds rm) = ORSet (S.insert (e, (r, seqNo + 1)) adds) rm
    where -- Our own tags are never dropped from `adds`, so this never reuses a tag.
      seqNo = maximum (0 : [n | (_, (r', n)) <- S.toList adds, r' == r])
  update _ (Remove e) (ORSet adds rm) =
    ORSet adds (rm `S.union` S.fromList [t | (e', t) <- S.toList adds, e' == e])
  merge (ORSet a r) (ORSet a' r') = ORSet (S.union a a') (S.union r r')
  leq (ORSet a r) (ORSet a' r') = S.isSubsetOf a a' && S.isSubsetOf r r'
  value (ORSet adds rm) = S.fromList [e | (e, t) <- S.toList adds, t `S.notMember` rm]
