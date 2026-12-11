#!/bin/sh
# The client configures the peer namespace through the server; routes are then
# deleted over netlink.
cd "$(dirname "$0")" && . ../testlib.sh
veth_peer n5 10.5.0.1/24 ""
peer=$(mac_of p-n5 n5)
out=/tmp/05.out

ip netns exec n5 ./remote_ifconfig_server p-n5 3 >$out &
server=$!
wait_for $out waiting
./remote_ifconfig_client v-n5 "$peer" address p-n5 10.5.0.2 >/dev/null
sleep 0.2
./remote_ifconfig_client v-n5 "$peer" short >/dev/null
sleep 0.2
./remote_ifconfig_client v-n5 "$peer" route 10.50.0.0 255.255.255.0 10.5.0.1 >/dev/null
timeout 5 sh -c "while kill -0 $server 2>/dev/null; do sleep 0.1; done"
contains "the server ignores a short frame" $out '^ignored: .* too short'
ip -n n5 -4 -o addr show p-n5 >$out
contains "the address request sets the peer's address" $out 'inet 10\.5\.0\.2/'
ip -n n5 route >$out
contains "the route request adds the route" $out '^10\.50\.0\.0/24 via 10\.5\.0\.1 dev p-n5'

in_peer() { ip netns exec n5 "$@"; }
in_peer ./netlink_route_delete 10.50.0.0 24 10.5.0.1 p-n5 >/dev/null
ip -n n5 route >$out
lacks "netlink deletes the route added by SIOCADDRT" $out '^10\.50\.0\.0/24'

ip -n n5 route add 10.60.0.0/24 via 10.5.0.1
in_peer ./netlink_route_delete 10.60.0.0 24 10.5.0.1 p-n5 >/dev/null
ip -n n5 route >$out
lacks "netlink deletes a route added by ip route add" $out '^10\.60\.0\.0/24'

if in_peer ./netlink_route_delete 10.70.0.0 24 10.5.0.1 p-n5 2>$out; then
    bad "deleting a route that does not exist fails"
else
    contains "deleting a route that does not exist fails" $out 'No such process'
fi
finish
