// Armstrong's process ring with goroutines: N goroutines connected by
// unbuffered channels pass a token around the ring M times.
// Usage: go run . 1000 10000 100000
package main

import (
	"fmt"
	"os"
	"strconv"
	"sync"
	"time"
)

const rounds = 10

// Ring returns the spawn time, the token time and the hops counted by the token.
func Ring(n, m int) (spawn, pass time.Duration, hops int) {
	total := n * m
	done := make(chan int)
	var wg sync.WaitGroup

	t0 := time.Now()
	// chans[i] is the inbox of goroutine i; goroutine i writes to chans[i+1].
	chans := make([]chan int, n)
	for i := range chans {
		chans[i] = make(chan int) // unbuffered: each send is a rendezvous
	}
	for i := 0; i < n; i++ {
		in, out, last := chans[i], chans[(i+1)%n], i == n-1
		wg.Add(1)
		go func() {
			defer wg.Done()
			for token := range in {
				if token+1 == total {
					done <- token + 1
				} else {
					out <- token + 1
				}
			}
			// Shutdown cascades around the ring; the last goroutine must not
			// close chans[0], which the caller has already closed.
			if !last {
				close(out)
			}
		}()
	}
	t1 := time.Now()
	chans[0] <- 0
	hops = <-done
	t2 := time.Now()
	close(chans[0])
	wg.Wait()
	return t1.Sub(t0), t2.Sub(t1), hops
}

func main() {
	fmt.Printf("go      %-10s %8s %10s %14s %12s\n", "", "N", "spawn ms", "us/process", "ns/message")
	for _, arg := range os.Args[1:] {
		n, err := strconv.Atoi(arg)
		if err != nil || n < 2 { // n = 1 would send to its own unbuffered inbox: deadlock
			fmt.Fprintln(os.Stderr, "usage: go run . N... (N >= 2)")
			os.Exit(2)
		}
		spawn, pass, hops := Ring(n, rounds)
		if hops != n*rounds { // correctness check
			fmt.Fprintf(os.Stderr, "wrong count: %d, want %d\n", hops, n*rounds)
			os.Exit(1)
		}
		fmt.Printf("go      %-10s %8d %10.1f %14.2f %12.1f\n", "goroutine", n,
			float64(spawn.Microseconds())/1000, float64(spawn.Nanoseconds())/1000/float64(n),
			float64(pass.Nanoseconds())/float64(hops))
	}
}
