#!/bin/sh
# Frames between this namespace and a peer namespace joined by a veth pair.
cd "$(dirname "$0")" && . ../testlib.sh
veth_peer n3 10.3.0.1/24 10.3.0.2/24
here=$(mac_of v-n3)
peer=$(mac_of p-n3 n3)
out=/tmp/03.out
in_peer() { ip netns exec n3 "$@"; }

# Sender and receiver.
in_peer ./eth_receiver p-n3 2 >$out &
receiver=$!
wait_for $out listening
./eth_sender v-n3 "$peer" "hello frames" 2 >/dev/null
wait $receiver
expect "the receiver gets both frames" 2 "$(grep -c "from $here to $peer: hello frames$" $out)"
contains "short frames are padded to 60 bytes" $out '^60 bytes from'

# A forwarder that sends frames back out of the interface they came in on.
timeout 2 ip netns exec n3 ./eth_forwarder p-n3 p-n3 "$here" >$out &
forwarder=$!
wait_for $out forwarding
timeout 2 ./eth_receiver v-n3 >/tmp/03.back &
back=$!
sleep 0.3
./eth_sender v-n3 "$peer" "round trip" 3 >/dev/null
wait $forwarder $back
expect "the forwarder sends each frame once" 3 "$(grep -c '^forwarded 60 bytes' $out)"
expect "the frames come back with the peer as source" 3 "$(grep -c "from $peer to $here: round trip$" /tmp/03.back)"

# The BPF filter lets through UDP port 53 and nothing else. The peer's own
# outgoing DNS datagram passes the filter too, and must be skipped as outgoing.
in_peer ./eth_filter_receiver p-n3 2 >$out &
receiver=$!
wait_for $out listening
in_peer bash -c "echo outgoing >/dev/udp/10.3.0.1/53"
sleep 0.1
for port in 5353 53 123 53; do
    bash -c "echo port $port >/dev/udp/10.3.0.2/$port"
    sleep 0.1
done
timeout 3 sh -c "while kill -0 $receiver 2>/dev/null; do sleep 0.1; done"
expect "the filter passes exactly the two DNS datagrams" 2 "$(grep -c '10\.3\.0\.1:[0-9]* -> 10\.3\.0\.2:53,' $out)"
lacks "nothing else passes" $out ':(5353|123),'
lacks "the peer's own outgoing datagram is not reported" $out '10\.3\.0\.2:[0-9]* -> 10\.3\.0\.1:53,'
finish
