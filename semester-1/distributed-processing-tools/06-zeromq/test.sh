#!/bin/sh
# Starts the three services on spare ports and talks to each one.
set -eu
cd "$(dirname "$0")"
./server 15610 16010 16015 >/tmp/zmq-server.log 2>&1 &
server=$!
trap 'kill $server 2>/dev/null' EXIT
fail=0
check() {   # description, expected, actual
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: expected [$2], got [$3]"; fail=1; fi
}
check "REQ-REP: three replies" "echo: message 1
echo: message 2
echo: message 3" "$(./client rep tcp://localhost:15610 3)"
check "PUB-SUB: three ticks" 3 "$(./client sub tcp://localhost:16010 3 | grep -c '^tick [0-9]*$')"
./client push tcp://localhost:16015 3
sleep 0.5
check "PUSH-PULL: three messages pulled" 3 "$(grep -c '^pulled: message [123]$' /tmp/zmq-server.log)"
exit $fail
