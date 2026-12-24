{-# LANGUAGE TypeFamilies #-}

-- | Two replicated types that fit the CRDT class and break its laws. The type checker accepts
-- them; only the properties in test/Laws.hs tell them apart from the real CRDTs.
module Naive (SumCounter, Incoming) where

import CRDT

-- | One integer, merge = (+). Commutative and associative, but not idempotent: receiving the
-- same state twice (a duplicated gossip message, or merging with yourself) counts it twice.
newtype SumCounter = SumCounter Int deriving (Eq, Show)

instance CRDT SumCounter where
  type Op SumCounter = GOp
  type Value SumCounter = Int
  initial = SumCounter 0
  update _ Inc (SumCounter n) = SumCounter (n + 1)
  merge (SumCounter a) (SumCounter b) = SumCounter (a + b)
  leq (SumCounter a) (SumCounter b) = a <= b
  value (SumCounter n) = n

-- | A register whose merge takes the incoming state. Idempotent and associative, but not
-- commutative: two replicas that exchange states simply swap values and never agree.
newtype Incoming = Incoming Int deriving (Eq, Show)

instance CRDT Incoming where
  type Op Incoming = LWWOp
  type Value Incoming = Int
  initial = Incoming 0
  update _ (Assign v) _ = Incoming v
  merge _ incoming = incoming
  leq _ _ = True -- there is no order that makes "take the incoming" a join
  value (Incoming v) = v
