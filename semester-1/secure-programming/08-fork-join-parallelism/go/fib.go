package main

import "sync"

func serialFib(n int) int64 {
	if n < 2 {
		return int64(n)
	}
	return serialFib(n-1) + serialFib(n-2)
}

// Fib is spawn fib(n-1); fib(n-2); sync, with a goroutine per spawn.
// The Go scheduler is also work stealing: each P (GOMAXPROCS of them) has a
// local run queue, a new goroutine goes onto the current P's queue, and an
// idle P steals half of another's. A goroutine blocked in Wait is parked
// with a small growable stack, so even millions of spawns are affordable.
func Fib(n, cutoff int) int64 {
	if n < 2 || n < cutoff {
		return serialFib(n)
	}
	var x int64
	var wg sync.WaitGroup
	wg.Go(func() { x = Fib(n-1, cutoff) }) // spawn
	y := Fib(n-2, cutoff)                  // continuation runs in this goroutine
	wg.Wait()                              // sync: Wait also orders the write to x before the read
	return x + y
}

// Work and Span are the closed forms that java/Check.java verifies against the
// instrumented run: one unit per call, calls below the cutoff are serial.
func Work(n int) int64 {
	return 2*serialFib(n+1) - 1
}

func Span(n, cutoff int) int64 {
	switch {
	case cutoff < 2:
		return int64(max(n, 1))
	case n < cutoff-1:
		return Work(n)
	default:
		return int64(n-cutoff) + 2*serialFib(cutoff)
	}
}
