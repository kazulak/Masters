#!/bin/sh
# Configures a dummy interface with each program and checks the result with ip(8).
cd "$(dirname "$0")" && . ../testlib.sh
ip link add t02 type dummy
defer "ip link del t02 2>/dev/null"
out=/tmp/02.out

./ifsetup t02 10.2.0.1 255.255.255.0 >$out 2>&1
ip -4 -o addr show t02 >$out
contains "ifsetup sets address and netmask" $out 'inet 10\.2\.0\.1/24'
ip -o link show t02 >$out
contains "ifsetup brings the interface up" $out '<.*UP.*>'

./ifinfo >$out
contains "ifinfo lists the interface with its address" $out '^t02	mac:[0-9A-F:]{17}	inet_addr:10\.2\.0\.1$'
./ifaddrs >$out
contains "ifaddrs reports the IPv4 address" $out 'IPv4 Address: 10\.2\.0\.1'
contains "ifaddrs reports the netmask" $out 'Netmask: 255\.255\.255\.0'

./if_promisc t02 1 >/dev/null && ip -o link show t02 >$out
contains "if_promisc 1 sets PROMISC" $out 'PROMISC'
./if_promisc t02 0 >/dev/null && ip -o link show t02 >$out
lacks "if_promisc 0 clears PROMISC" $out 'PROMISC'

./if_updown t02 0 >/dev/null && ip -o link show t02 >$out
lacks "if_updown 0 brings it down" $out '<([^>]*,)?UP[,>]'
./if_updown t02 1 >/dev/null && ip -o link show t02 >$out
contains "if_updown 1 brings it up" $out '<([^>]*,)?UP[,>]'

if ./if_updown t02 1x >/dev/null 2>&1; then bad "if_updown rejects '1x'"; else ok "if_updown rejects '1x'"; fi
if ./if_promisc t02 '' >/dev/null 2>&1; then bad "if_promisc rejects an empty switch"; else ok "if_promisc rejects an empty switch"; fi
finish
