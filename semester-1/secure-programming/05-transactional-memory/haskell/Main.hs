-- The same transfers and bounded buffer as the Java STM, with GHC's Control.Concurrent.STM.
-- The type system does the job that discipline does in Java: TVars can only be touched inside
-- the STM monad, `atomically` is the only way out of it, and IO (which cannot be re-executed)
-- cannot happen inside a transaction at all.
module Main (main) where

import Control.Concurrent (forkIO)
import Control.Concurrent.MVar (newEmptyMVar, putMVar, takeMVar)
import Control.Concurrent.STM
import Control.Monad (forM, forM_, replicateM, replicateM_, unless, when)
import Data.IORef (atomicModifyIORef', newIORef, readIORef)
import System.Exit (exitFailure)

-- Bank ---------------------------------------------------------------------------------------

transfer :: TVar Int -> TVar Int -> Int -> STM ()
transfer from to amount = do
  modifyTVar' from (subtract amount)
  modifyTVar' to (+ amount)

-- Bounded buffer from conditional critical regions -------------------------------------------

data Buffer a = Buffer Int (TVar [a]) -- capacity, items oldest first

newBuffer :: Int -> STM (Buffer a)
newBuffer cap = Buffer cap <$> newTVar []

-- `check c` is `unless c retry`: the guard of a conditional critical region. GHC blocks the
-- thread until one of the TVars this transaction read is written, then runs it again.
put :: Buffer a -> a -> STM ()
put (Buffer cap items) x = do
  xs <- readTVar items
  check (length xs < cap)
  writeTVar items (xs ++ [x])

take' :: Buffer a -> STM a
take' (Buffer _ items) = do
  xs <- readTVar items
  case xs of
    [] -> retry
    (x : rest) -> writeTVar items rest >> pure x

size :: Buffer a -> STM Int
size (Buffer _ items) = length <$> readTVar items

-- Composition ---------------------------------------------------------------------------------

-- Sequential composition: two operations, one transaction. If `put` retries, the `take'` is
-- undone with it. With locks, `move` would need both buffers' locks in a fixed order.
move :: Buffer a -> Buffer a -> STM ()
move from to = take' from >>= put to

-- Alternative composition: `orElse` runs the second transaction if the first retries. Taking
-- from whichever buffer has an item needs no change to `take'` at all.
takeEither :: Buffer a -> Buffer a -> STM a
takeEither a b = take' a `orElse` take' b

-- Tests ---------------------------------------------------------------------------------------

concurrently :: [IO ()] -> IO ()
concurrently actions = do
  dones <- forM actions $ \act -> do
    done <- newEmptyMVar
    _ <- forkIO (act >> putMVar done ())
    pure done
  mapM_ takeMVar dones

report :: String -> Bool -> String -> IO Bool
report name ok detail = do
  putStrLn ((if ok then "PASS " else "FAIL ") ++ name ++ ": " ++ detail)
  pure ok

testTransfers :: IO Bool
testTransfers = do
  accounts <- replicateM 4 (newTVarIO 1000)
  let worker seed = forM_ [1 .. 20000 :: Int] $ \i -> do
        let f = (seed + i) `mod` 4
            t = (seed + 3 * i + 1) `mod` 4
        when (f /= t) $ atomically (transfer (accounts !! f) (accounts !! t) (i `mod` 50))
  concurrently (map worker [0 .. 7])
  total <- atomically (sum <$> mapM readTVar accounts)
  report "transfers keep the total" (total == 4000) ("total=" ++ show total)

testBuffer :: IO Bool
testBuffer = do
  buf <- newBufferIO
  consumed <- newIORef (0 :: Int)
  let n = 5000
      producer = forM_ [1 .. n] (atomically . put buf)
      consumer = replicateM_ n $ do
        x <- atomically (take' buf)
        atomicModifyIORef' consumed (\s -> (s + x, ()))
  concurrently (replicate 3 producer ++ replicate 3 consumer)
  got <- readIORef consumed
  let expected = 3 * n * (n + 1) `div` 2
  report "CCR bounded buffer" (got == expected) ("consumed sum=" ++ show got ++ ", expected=" ++ show expected)
  where
    newBufferIO = atomically (newBuffer 4) :: IO (Buffer Int)

testCompose :: IO Bool
testCompose = do
  (a, b) <- atomically $ do
    a <- newBuffer 2
    b <- newBuffer 1
    put a 1 >> put a 2
    pure (a, b)
  atomically (move a b) -- moves 1, b is now full
  -- A second move blocks; whatever the timing, a keeps its item until b is drained.
  done <- newEmptyMVar
  _ <- forkIO (atomically (move a b) >> putMVar done ())
  sizeA <- atomically (size a)
  first <- atomically (take' b)
  takeMVar done
  second <- atomically (takeEither a b) -- a is empty now: take' a retries, orElse tries b
  report "composed move and orElse" (sizeA == 1 && first == 1 && second == (2 :: Int))
    ("a kept " ++ show sizeA ++ ", b delivered " ++ show first ++ " then " ++ show second)

main :: IO ()
main = do
  results <- sequence [testTransfers, testBuffer, testCompose]
  if and results then putStrLn "ALL PASSED" else putStrLn "FAILED"
  unless (and results) exitFailure
