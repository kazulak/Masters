#!/bin/sh
# Echo over two SCTP streams on the loopback interface. The kernel must have
# SCTP (the sctp module, loaded on the host: containers cannot load modules).
cd "$(dirname "$0")" && . ../testlib.sh
if ! python3 -c 'import socket; socket.socket(socket.AF_INET, socket.SOCK_STREAM, 132)' 2>/dev/null; then
    echo "FAIL the kernel has no SCTP: run modprobe sctp on the host"
    exit 1
fi
out=/tmp/07.out
./sctp_server 15070 4 >$out &
server=$!
wait_for $out listening
timeout 10 ./sctp_client 127.0.0.1 15070 4 >/tmp/07.client
timeout 5 sh -c "while kill -0 $server 2>/dev/null; do sleep 0.1; done"

for i in 1 2 3 4; do
    s=$(( (i - 1) % 2 ))
    contains "message $i is echoed on stream $s" /tmp/07.client "^sent on stream $s, echo on stream $s: message $i\$"
    contains "the server receives message $i on stream $s" $out "^stream $s from 127\.0\.0\.1: message $i\$"
done
contains "the server is told when the association comes up" $out '^association [0-9]+ with 127\.0\.0\.1: up$'
finish
