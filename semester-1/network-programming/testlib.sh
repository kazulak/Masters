# Helpers for the topic tests, sourced by each test.sh.
#
# The tests need root with CAP_NET_ADMIN in a network namespace of their own:
# run them with `make test` from the course folder, which uses the privileged
# course container. They build their own namespaces and veth pairs and remove
# them on exit.

fail=0
cleanups=""

if [ "$(id -u)" != 0 ] || ! ip link add psiec-probe type dummy 2>/dev/null; then
    echo "FAIL needs root and CAP_NET_ADMIN: run make test from the course folder"
    exit 1
fi
ip link del psiec-probe

on_exit() { eval "$cleanups"; }
trap on_exit EXIT
defer() { cleanups="$*; $cleanups"; }

ok()   { echo "ok   $1"; }
bad()  { echo "FAIL $1"; fail=1; }

# expect DESCRIPTION EXPECTED ACTUAL
expect() {
    if [ "$2" = "$3" ]; then ok "$1"; else bad "$1: expected '$2', got '$3'"; fi
}

# contains DESCRIPTION FILE PATTERN   (extended regex)
contains() {
    if grep -Eq -- "$3" "$2"; then ok "$1"; else bad "$1: no line matches '$3' in:"; sed -n 1,15p "$2"; fi
}

# lacks DESCRIPTION FILE PATTERN
lacks() {
    if grep -Eq -- "$3" "$2"; then bad "$1: a line matches '$3':"; grep -E -- "$3" "$2" | head -5; else ok "$1"; fi
}

# wait_for FILE PATTERN: wait up to 5 s for a line (a server's ready message)
wait_for() {
    for _ in $(seq 50); do grep -Eq -- "$2" "$1" 2>/dev/null && return 0; sleep 0.1; done
    echo "FAIL timed out waiting for '$2' in $1:"; sed -n 1,10p "$1"; exit 1
}

# veth_peer NS LOCAL_CIDR PEER_CIDR
# Creates namespace NS and a veth pair: v-NS here, p-NS inside NS, both up,
# with the given addresses ("" for none). IPv6 is off on both ends so that
# router solicitations and the like do not add packets to the tests.
veth_peer() {
    ns=$1
    ip netns add "$ns"
    defer "ip netns del $ns 2>/dev/null"
    ip link add "v-$ns" type veth peer name "p-$ns"
    ip link set "p-$ns" netns "$ns"
    sysctl -qw "net.ipv6.conf.v-$ns.disable_ipv6=1"
    ip netns exec "$ns" sysctl -qw "net.ipv6.conf.p-$ns.disable_ipv6=1"
    [ -n "$2" ] && ip addr add "$2" dev "v-$ns"
    [ -n "$3" ] && ip -n "$ns" addr add "$3" dev "p-$ns"
    ip link set "v-$ns" up
    ip -n "$ns" link set "p-$ns" up
    ip -n "$ns" link set lo up
}

# mac_of IFACE [NS]
mac_of() {
    if [ -n "${2:-}" ]; then ip -n "$2" -br link show "$1"; else ip -br link show "$1"; fi | awk '{print $3}'
}

finish() { exit $fail; }
