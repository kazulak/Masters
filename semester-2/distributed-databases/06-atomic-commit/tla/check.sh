#!/bin/sh
# Runs TLC on every model and checks that each ends the way the README says.
# Exit status 0 only if all of them do. Needs Java 11+ and tla2tools.jar:
#   TLA2TOOLS=/path/to/tla2tools.jar ./check.sh   (default: ./tla2tools.jar)
set -u
cd "$(dirname "$0")"
jar=${TLA2TOOLS:-tla2tools.jar}
[ -f "$jar" ] || { echo "tla2tools.jar not found at '$jar' (set TLA2TOOLS)"; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
status=0

# check <model> <text TLC must print>
check() {
    java -XX:+UseParallelGC -cp "$jar" tlc2.TLC -workers 1 -noGenerateSpecTE \
        -metadir "$tmp/$1" -config "$1.cfg" TwoPC.tla > "$tmp/$1.out" 2>&1
    states=$(grep -o '[0-9,]* distinct states found' "$tmp/$1.out" | tail -n 1)
    if grep -q "$2" "$tmp/$1.out"; then
        echo "ok   $1: $2 ($states)"
    else
        echo "FAIL $1: expected '$2'; TLC said:"
        cat "$tmp/$1.out"
        status=1
    fi
}

check TwoPC       "No error has been found"
check TwoPCBroken "Invariant Consistent is violated"
# BFS checks invariants on every reachable state before it checks liveness,
# so reaching this message means TypeOK and Consistent held on all of them.
check TwoPCCrash  "Temporal property EveryPreparedRMDecides was violated"
exit $status
