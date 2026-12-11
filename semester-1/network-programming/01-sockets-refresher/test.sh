#!/bin/sh
# A client talks to an upstream server through the relay, over IPv4 and IPv6.
cd "$(dirname "$0")" && . ../testlib.sh
log=/tmp/01-forwarder.log
./tcp_forwarder 15000 localhost 15001 >$log 2>&1 &
defer "kill $!"
wait_for $log listening

for host in 127.0.0.1 ::1; do
    printf 'greeting from upstream\n' >/tmp/01-greeting
    nc -N -l 127.0.0.1 15001 </tmp/01-greeting >/tmp/01-received &
    upstream=$!
    sleep 0.2
    printf 'request\n' | timeout 5 ./getaddrinfo_client "$host" 15000 >/tmp/01-reply 2>/dev/null
    wait $upstream
    expect "client via $host gets the upstream reply" "greeting from upstream" "$(cat /tmp/01-reply)"
    expect "upstream gets the client request via $host" "request" "$(cat /tmp/01-received)"
done
contains "an IPv4 client appears as an IPv4-mapped address" $log 'connection from \[::ffff:127\.0\.0\.1\]'
contains "an IPv6 client appears as ::1" $log 'connection from \[::1\]'
finish
