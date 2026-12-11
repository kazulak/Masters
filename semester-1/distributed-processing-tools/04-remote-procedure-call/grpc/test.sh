#!/bin/sh
# Eight clients increment the counter 500 times each, at the same time.
# Without the server's mutex, concurrent handlers lose updates.
set -eu
cd "$(dirname "$0")"
addr=127.0.0.1:50061
./counter_server $addr 2>/dev/null &
server=$!
trap 'kill $server 2>/dev/null' EXIT
for i in $(seq 50); do ./counter_client $addr value >/dev/null 2>&1 && break; sleep 0.1; done

pids=""
for c in 1 2 3 4 5 6 7 8; do ./counter_client $addr increment 1 500 >/dev/null & pids="$pids $!"; done
for p in $pids; do wait "$p" || { echo "FAIL a client exited with an error"; exit 1; }; done
value=$(./counter_client $addr value)
if [ "$value" = 4000 ]; then echo "ok   8 x 500 concurrent increments -> 4000"; exit 0; fi
echo "FAIL 8 x 500 concurrent increments: expected 4000, got $value"; exit 1
