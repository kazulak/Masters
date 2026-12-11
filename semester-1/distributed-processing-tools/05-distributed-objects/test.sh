#!/bin/sh
# Starts each server on its own port and checks the clients' results.
set -eu
cd "$(dirname "$0")"
fail=0
pids=""
trap 'kill $pids 2>/dev/null' EXIT

wait_for() {   # log file, text
    for i in $(seq 100); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 0.1; done
    echo "server did not start: $(cat "$1")"; return 1
}
check() {      # description, expected, actual
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: expected $2, got $3"; fail=1; fi
}

java -cp build/counter CounterServer 11099 >/tmp/counter.log 2>&1 & pids="$pids $!"
java -cp build/buffer BufferServer 11199 5 >/tmp/buffer.log 2>&1 & pids="$pids $!"
wait_for /tmp/counter.log "bound"
wait_for /tmp/buffer.log "bound"

client() { java -cp build/counter CounterClient localhost 11099 "$@"; }
check "counter: increment 5" 5 "$(client increment 5)"
check "counter: decrement 2" 3 "$(client decrement 2)"
check "counter: value" 3 "$(client value)"
check "counter: interactive + 10" "> 13" "$(printf '+ 10\nquit\n' | client | head -1)"

java -cp build/buffer Consumers localhost 11199 3 100 >/tmp/consumed.txt &
consumers=$!
java -cp build/buffer Producers localhost 11199 3 100
wait $consumers
check "buffer: 300 items, each consumed once" \
    "$( (seq 1001 1100; seq 2001 2100; seq 3001 3100) | sort -n | md5sum)" \
    "$(sort -n /tmp/consumed.txt | md5sum)"
exit $fail
