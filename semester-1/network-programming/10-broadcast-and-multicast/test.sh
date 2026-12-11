#!/bin/sh
# One sender here; receivers here and in a peer namespace across a veth pair.
cd "$(dirname "$0")" && . ../testlib.sh
veth_peer n10 10.10.0.1/24 10.10.0.2/24
in_peer() { ip netns exec n10 "$@"; }

# chat_test DESCRIPTION SENDER_IFACE PEER_IFACE GROUP PORT [SOURCE]
chat_test() {
    ./udp_chat -i "$2" -c 1 "$4" "$5" </dev/null >/tmp/10.here &
    here=$!
    in_peer ./udp_chat -i "$3" -c 1 "$4" "$5" </dev/null >/tmp/10.peer &
    peer=$!
    wait_for /tmp/10.here joined
    wait_for /tmp/10.peer joined
    echo "hello $1" | ./udp_chat -i "$2" "$4" "$5" >/dev/null
    timeout 5 sh -c "while kill -0 $here 2>/dev/null || kill -0 $peer 2>/dev/null; do sleep 0.1; done"
    contains "$1: the peer receives the message" /tmp/10.peer ": hello $1\$"
    contains "$1: the sender's machine receives its own copy" /tmp/10.here ": hello $1\$"
}

chat_test "IPv4 multicast" v-n10 p-n10 239.1.2.3 15100

# IPv6 multicast needs IPv6 on the link; duplicate address detection is skipped
# so that the link-local addresses are usable at once.
sysctl -qw net.ipv6.conf.v-n10.accept_dad=0 net.ipv6.conf.v-n10.disable_ipv6=0
in_peer sysctl -qw net.ipv6.conf.p-n10.accept_dad=0 net.ipv6.conf.p-n10.disable_ipv6=0
chat_test "IPv6 multicast" v-n10 p-n10 ff12::1:2 15101

# Broadcast reaches every host on the link; the peer receives with a plain socket.
in_peer ./udp_chat -c 1 10.10.0.255 15102 </dev/null >/tmp/10.peer &
peer=$!
wait_for /tmp/10.peer joined
echo "hello broadcast" | ./udp_chat 10.10.0.255 15102 >/dev/null
timeout 5 sh -c "while kill -0 $peer 2>/dev/null; do sleep 0.1; done"
contains "broadcast: the peer receives the message" /tmp/10.peer '^10\.10\.0\.1: hello broadcast$'
finish
