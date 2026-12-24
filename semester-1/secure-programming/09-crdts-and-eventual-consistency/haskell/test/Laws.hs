{-# LANGUAGE ScopedTypeVariables, TypeApplications, AllowAmbiguousTypes, FlexibleContexts,
             UndecidableInstances #-}
{-# OPTIONS_GHC -Wno-orphans #-}

-- | The semilattice laws of Shapiro et al. as QuickCheck properties, checked for every CRDT,
-- and checked to *fail* for the naive types.
module Main (main) where

import Control.Monad (unless)
import qualified Data.Map.Strict as M
import System.Exit (exitFailure)
import Test.QuickCheck

import CRDT
import Naive

-- Generating states ------------------------------------------------------------------------

-- | A history of one system: local updates and one-way state transfers between replicas.
-- States are not generated independently, because uniqueness of LWW stamps and OR-Set tags is
-- an assumption of those CRDTs: two unrelated "replica A"s would both write stamp (1, A).
-- Shrinking a script (drop steps, simplify ops) gives short, readable counterexamples.
data Step o = Do Replica o | Send Replica Replica deriving Show -- Send from to

newtype Script s = Script [Step (Op s)]

instance Show (Op s) => Show (Script s) where
  show (Script steps) = show steps

instance Arbitrary Replica where
  arbitrary = elements [minBound ..]

instance Arbitrary GOp where arbitrary = pure Inc
instance Arbitrary PNOp where arbitrary = elements [Incr, Decr]
instance Arbitrary LWWOp where
  arbitrary = Assign <$> choose (0, 9)
  shrink (Assign v) = Assign <$> shrink v
instance Arbitrary SetOp where
  arbitrary = elements [Add, Remove] <*> elements "xy"
  shrink (Remove e) = [Add e]
  shrink (Add _) = []

instance Arbitrary o => Arbitrary (Step o) where
  arbitrary = frequency [(3, Do <$> arbitrary <*> arbitrary), (1, Send <$> arbitrary <*> arbitrary)]
  shrink (Do r o) = Do r <$> shrink o
  shrink (Send _ _) = []

instance Arbitrary (Op s) => Arbitrary (Script s) where
  arbitrary = Script <$> scale (min 15) (listOf arbitrary)
  shrink (Script steps) = Script <$> shrink steps

-- | The states of A, B and C after running the script.
run :: forall s. CRDT s => Script s -> [s]
run (Script steps) = M.elems (foldl step start steps)
  where
    start = M.fromList [(r, initial) | r <- [minBound ..]]
    step m (Do r o) = M.adjust (update r o) r m
    step m (Send from to) = M.adjust (`merge` (m M.! from)) to m

abc :: CRDT s => Script s -> (s, s, s)
abc sc = case run sc of
  [x, y, z] -> (x, y, z)
  _ -> error "three replicas"

-- The laws ---------------------------------------------------------------------------------

type Law s = Script s -> Property

commutative, associative, idempotent, leqIsMergeOrder, inflationary, converges
  :: forall s. (CRDT s, Arbitrary (Op s), Show (Op s)) => Law s
commutative sc = let (x, y, _) = abc sc in merge x y === merge y x
associative sc = let (x, y, z) = abc sc in merge (merge x y) z === merge x (merge y z)
idempotent sc = let (x, _, _) = abc sc in merge x x === x
-- x <= y exactly when y already contains x, i.e. the order is the one merge induces.
leqIsMergeOrder sc = let (x, y, _) = abc sc in leq x y === (merge x y == y)
-- Every update moves the state up, so merging the old state back in can never undo it.
inflationary sc = let (x, _, _) = abc sc in
  forAll arbitrary $ \o -> let x' = update A o x in leq x x' .&&. merge x' x === x'
-- The network delivers every state at least once, some twice, in any order: all orders agree.
converges sc = let states = run sc in
  forAll (shuffle . (states ++) =<< sublistOf states) $ \delivery ->
    foldr1 merge delivery === foldr1 merge states

laws :: forall s. (CRDT s, Arbitrary (Op s), Show (Op s)) => String -> [(String, Property)]
laws name =
  [ (name ++ ": " ++ law, property p)
  | (law, p) <- [ ("merge is commutative", commutative @s), ("merge is associative", associative @s)
                , ("merge is idempotent", idempotent @s), ("leq agrees with merge", leqIsMergeOrder @s)
                , ("update is inflationary", inflationary @s), ("replicas converge", converges @s) ] ]

-- | The suite passes only if QuickCheck finds a counterexample: the test can fail for the
-- reason it tests, and the shrunk counterexample is printed.
broken :: String -> Property -> (String, Property)
broken name p = (name ++ " (expected to fail)", expectFailure p)

main :: IO ()
main = do
  results <- mapM check $
    laws @GCounter "G-Counter" ++ laws @PNCounter "PN-Counter"
      ++ laws @LWWRegister "LWW-Register" ++ laws @ORSet "OR-Set"
      ++ [ broken "SumCounter: merge is idempotent" (property (idempotent @SumCounter))
         , broken "SumCounter: replicas converge" (property (converges @SumCounter))
         , broken "Incoming: merge is commutative" (property (commutative @Incoming)) ]
  unless (and results) exitFailure
  where
    check (name, p) = do
      putStrLn ("--- " ++ name)
      isSuccess <$> quickCheckWithResult stdArgs { maxSuccess = 500 } p
