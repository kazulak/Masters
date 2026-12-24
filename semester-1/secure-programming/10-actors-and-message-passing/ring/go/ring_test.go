package main

import "testing"

func TestTokenMakesEveryHop(t *testing.T) {
	for _, n := range []int{2, 3, 100, 10000} {
		if _, _, hops := Ring(n, 3); hops != n*3 {
			t.Errorf("n=%d: token made %d hops, want %d", n, hops, n*3)
		}
	}
}
