#!/bin/sh
# Starts rpcbind (if needed) and the counter server, then calls it over UDP and TCP.
set -eu
cd "$(dirname "$0")"
pgrep -x rpcbind >/dev/null || rpcbind
./counter_server 2>/dev/null &
server=$!
trap 'kill $server 2>/dev/null' EXIT
for i in 1 2 3 4 5 6 7 8 9 10; do rpcinfo -p 2>/dev/null | grep -q 538063958 && break; sleep 0.2; done

fail=0
check() {   # description, expected, actual
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: expected $2, got $3"; fail=1; fi
}
check "increment 5 over UDP" 5 "$(./counter_client localhost increment 5 udp)"
check "increment 7 over TCP" 12 "$(./counter_client localhost increment 7 tcp)"
check "decrement 2 over UDP" 10 "$(./counter_client localhost decrement 2)"
check "value over TCP" 10 "$(./counter_client localhost value tcp)"
exit $fail
