#!/bin/sh
# Clients over 127.0.0.1 and ::1 against each server mode (bash's /dev/tcp is the client).
cd "$(dirname "$0")" && . ../testlib.sh
out=/tmp/08.out
ask() { timeout 3 bash -c "cat </dev/tcp/$1/15080" 2>/dev/null; }

./dualstack_server 15080 dual 2 >$out &
wait_for $out listening
expect "dual: an IPv4 client is IPv4-mapped" "you are ::ffff:127.0.0.1 (IPv6 socket, IPv4-mapped)" "$(ask 127.0.0.1)"
expect "dual: an IPv6 client" "you are ::1 (IPv6 socket)" "$(ask ::1)"
wait

./dualstack_server 15080 v6only 1 >$out &
wait_for $out listening
expect "v6only: an IPv4 client is refused" "" "$(ask 127.0.0.1)"
expect "v6only: an IPv6 client" "you are ::1 (IPv6 socket)" "$(ask ::1)"
wait

./dualstack_server 15080 two 2 >$out &
wait_for $out listening
expect "two: an IPv4 client arrives on the IPv4 socket" "you are 127.0.0.1 (IPv4 socket)" "$(ask 127.0.0.1)"
expect "two: an IPv6 client arrives on the IPv6 socket" "you are ::1 (IPv6 socket)" "$(ask ::1)"
wait
finish
