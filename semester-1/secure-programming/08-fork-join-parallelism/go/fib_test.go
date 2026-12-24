package main

import (
	"runtime"
	"testing"
)

// Correctness only: the goroutine version equals the serial one for every
// GOMAXPROCS and cutoff. Sizes stay small so `go test -race` stays under its
// limit of 8128 live goroutines.
func TestFibMatchesSerial(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for p := 1; p <= 4; p++ {
		runtime.GOMAXPROCS(p)
		for _, cutoff := range []int{0, 5, 10} {
			for n := 0; n <= 18; n++ {
				if got, want := Fib(n, cutoff), serialFib(n); got != want {
					t.Errorf("P=%d cutoff=%d: Fib(%d) = %d, want %d", p, cutoff, n, got, want)
				}
			}
		}
	}
}

// The closed forms for small n, from the recurrences W(n) = W(n-1) + W(n-2) + 1
// and S(n) = 1 + max(S(n-1), S(n-2)), with calls below the cutoff in series.
func TestWorkAndSpan(t *testing.T) {
	var work, span func(n, cutoff int) int64
	work = func(n, cutoff int) int64 {
		if n < 2 {
			return 1
		}
		return 1 + work(n-1, cutoff) + work(n-2, cutoff)
	}
	span = func(n, cutoff int) int64 {
		if n < 2 {
			return 1
		}
		if n < cutoff {
			return work(n, cutoff)
		}
		return 1 + max(span(n-1, cutoff), span(n-2, cutoff))
	}
	for n := 0; n <= 20; n++ {
		for _, cutoff := range []int{0, 2, 3, 5, 8} {
			if got, want := Work(n), work(n, cutoff); got != want {
				t.Errorf("Work(%d) = %d, want %d", n, got, want)
			}
			if got, want := Span(n, cutoff), span(n, cutoff); got != want {
				t.Errorf("Span(%d, %d) = %d, want %d", n, cutoff, got, want)
			}
		}
	}
}
