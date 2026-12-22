#!/bin/sh
# ping and protocol-222 datagrams across a veth pair to a peer namespace.
cd "$(dirname "$0")" && . ../testlib.sh
veth_peer n6 10.6.0.1/24 10.6.0.2/24
out=/tmp/06.out

# Another pinger runs at the same time: its replies reach our raw socket too.
ping -q -c 20 -i 0.05 10.6.0.2 >/dev/null 2>&1 &
timeout 10 ./ping -c 3 -i 200 10.6.0.2 >$out
expect "ping gets a reply to each request" 3 "$(grep -c '^24 bytes from 10\.6\.0\.2: icmp_seq=[123] ttl=64 time=' $out)"
rtt=$(sed -n 's/.*icmp_seq=1 .*time=\([0-9.]*\) ms/\1/p' $out)
if awk "BEGIN { exit !($rtt > 0 && $rtt < 1000) }"; then ok "ping's round-trip time is between 0 and 1000 ms ($rtt)"; else bad "ping's round-trip time is between 0 and 1000 ms: $rtt"; fi
contains "ping reports no loss" $out '3 packets transmitted, 3 received, 0% packet loss'

# The peer stops answering echo requests: no reply and no error comes back.
ip netns exec n6 sysctl -qw net.ipv4.icmp_echo_ignore_all=1
if timeout 10 ./ping -c 2 -W 300 -i 100 10.6.0.2 >$out; then bad "ping fails when nothing answers"; else ok "ping fails when nothing answers"; fi
expect "ping times out each request" 2 "$(grep -c '^no reply for icmp_seq=[12] within 300 ms' $out)"
ip netns exec n6 sysctl -qw net.ipv4.icmp_echo_ignore_all=0

./raw_custom recv 1 >$out &
receiver=$!
ip netns exec n6 ./raw_custom relay 10.6.0.1 1 >/tmp/06.relay &
relay=$!
wait_for $out waiting
wait_for /tmp/06.relay waiting
./raw_custom send 10.6.0.2 "hello 222" >/dev/null
timeout 5 sh -c "while kill -0 $receiver 2>/dev/null; do sleep 0.1; done"
contains "the relay passes the datagram on" /tmp/06.relay '^relayed 9 bytes from 10\.6\.0\.1 to 10\.6\.0\.1'
contains "the receiver gets the relayed payload" $out '^from 10\.6\.0\.2: hello 222$'
finish
