#!/bin/sh
# arping and the protocol counter on a veth pair to a peer namespace.
cd "$(dirname "$0")" && . ../testlib.sh
veth_peer n4 10.4.0.1/24 10.4.0.2/24
ip -n n4 addr add 10.4.0.3/24 dev p-n4
peer=$(mac_of p-n4 n4)
out=/tmp/04.out

timeout 10 ./arping -c 3 -i 100 v-n4 10.4.0.3 >$out
expect "arping gets three replies" 3 "$(grep -c "^reply from 10\.4\.0\.3 \[$peer\]" $out)"
contains "arping reports a round-trip time" $out '^reply from .* seq=1 [0-9]+\.[0-9]{3} ms$'
if timeout 10 ./arping -c 2 -w 300 -i 100 v-n4 10.4.0.9 >$out; then bad "arping fails when no one answers"; else ok "arping fails when no one answers"; fi
expect "arping times out each request" 2 "$(grep -c '^no reply for seq=[12] within 300 ms' $out)"

# A live capture during three pings: three requests and three replies.
./pcap_protocol_stats v-n4 >$out &
stats=$!
wait_for $out capturing
ping -q -c 3 -i 0.2 10.4.0.2 >/dev/null
sleep 0.3
kill -INT $stats
wait $stats
expect "a live capture ends cleanly on Ctrl+C" 0 $?
contains "the live capture counts the six ICMP packets" $out '^  ICMP +6$'

# Traffic of each kind saved by tcpdump, then counted by pcap_protocol_stats -r
# and by tcpdump's own filters. (UDP to a closed port also draws ICMP errors.)
tcpdump -q -i v-n4 -w /tmp/04.pcap 2>/dev/null &
dump=$!
sleep 1
ping -q -c 3 -i 0.2 10.4.0.2 >/dev/null
bash -c 'echo one >/dev/udp/10.4.0.2/9; echo two >/dev/udp/10.4.0.2/9'
bash -c 'exec 3<>/dev/tcp/10.4.0.2/9' 2>/dev/null
sleep 0.5
kill -INT $dump
wait $dump
./pcap_protocol_stats -r /tmp/04.pcap >$out
for proto in arp icmp tcp udp ip; do
    want=$(tcpdump -r /tmp/04.pcap "$proto" 2>/dev/null | wc -l)
    case $proto in arp) label=ARP;; icmp) label='  ICMP';; tcp) label='  TCP';; udp) label='  UDP';; ip) label=IPv4;; esac
    got=$(grep "^$label " $out | awk '{print $NF}')
    expect "-r counts $proto packets as tcpdump does" "$want" "$got"
done
finish
