// Command forkjoin times the spawn/sync fib on goroutines for GOMAXPROCS = 1..NumCPU.
//
// Usage: go run . [n] [cutoff]
package main

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"time"
)

// millis returns the best of three timed runs after one warm-up, checking every result.
func millis(run func() int64, expected int64) float64 {
	run()
	best := time.Duration(1 << 62)
	for range 3 {
		t0 := time.Now()
		v := run()
		best = min(best, time.Since(t0))
		if v != expected {
			panic(fmt.Sprintf("got %d, expected %d", v, expected))
		}
	}
	return float64(best.Microseconds()) / 1000
}

func arg(i, def int) int {
	if len(os.Args) > i {
		if v, err := strconv.Atoi(os.Args[i]); err == nil {
			return v
		}
	}
	return def
}

func main() {
	n, cutoff := arg(1, 32), arg(2, 15)
	expected := serialFib(n)
	work, span := Work(n), Span(n, cutoff)

	serial := millis(func() int64 { return serialFib(n) }, expected)
	unit := serial / float64(work)
	fmt.Printf("fib(%d), cutoff %d: T1 = %d units, Tinf = %d units, parallelism %.0f\n",
		n, cutoff, work, span, float64(work)/float64(span))
	fmt.Printf("serial: %.1f ms (%.2f ns per unit)\n\n", serial, unit*1e6)

	fmt.Println(" P   goroutines  speed-up   max(T1/P,Tinf) T1/P+Tinf   (bounds in ms, from the serial unit cost)")
	for p := 1; p <= runtime.NumCPU(); p++ {
		runtime.GOMAXPROCS(p)
		t := millis(func() int64 { return Fib(n, cutoff) }, expected)
		lower := max(float64(work)/float64(p), float64(span)) * unit
		greedy := (float64(work)/float64(p) + float64(span)) * unit
		fmt.Printf("%2d %9.1f ms %8.2fx %11.1f ms %8.1f ms\n", p, t, serial/t, lower, greedy)
	}
}
