#!/bin/sh
# Model-check Paxos.tla with TLC twice: correct Paxos must satisfy Agreement in every
# reachable state of the model, and the broken proposer must violate it.
# Exit 0 only if both happen. The jar comes from $TLA2TOOLS (default: ./tla2tools.jar).
set -u
cd "$(dirname "$0")"
JAR=${TLA2TOOLS:-tla2tools.jar}
[ -f "$JAR" ] || { echo "tla2tools.jar not found at $JAR (set TLA2TOOLS)"; exit 2; }
META=$(mktemp -d)
trap 'rm -rf "$META"' EXIT

# -deadlock turns deadlock checking OFF: a run in which every message has been received
# and no proposer starts a new ballot is a normal end, not a bug.
tlc() {
    cfg=$1; shift
    java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -deadlock -noGenerateSpecTE \
        -metadir "$META/$cfg" -config "$cfg.cfg" "$@" Paxos.tla
}

status=0
echo "== Paxos.cfg: correct Paxos, every interleaving of the model"
tlc Paxos -workers auto >"$META/ok.out" 2>&1
grep -E "^[0-9]+ states generated|^Finished in" "$META/ok.out"
if grep -q "No error has been found" "$META/ok.out"; then
    echo "OK: Agreement holds in every reachable state"
else
    cat "$META/ok.out"; echo "FAIL: expected no error"; status=1
fi

# One worker: breadth-first search then reports the same shortest trace on every run.
echo "== PaxosBroken.cfg: the proposer ignores reported values"
tlc PaxosBroken -workers 1 >"$META/bad.out" 2>&1
sed -n '/^Error: Invariant/,/^[0-9]* states generated/p' "$META/bad.out"
if grep -q "Invariant Agreement is violated" "$META/bad.out"; then
    echo "OK: TLC found the Agreement violation"
else
    cat "$META/bad.out"; echo "FAIL: expected an Agreement violation"; status=1
fi
exit $status
