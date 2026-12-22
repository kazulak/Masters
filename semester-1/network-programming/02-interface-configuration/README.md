# Interface configuration

> Part of [Network Programming](../) · reading and changing network interfaces from C with `ioctl` and `getifaddrs`

## Why it matters

Tools like `ip` and `ifconfig` are thin wrappers around a few kernel calls. Doing it by hand shows
what an interface actually is to the kernel: a name, an index, flags, a hardware address and a
list of protocol addresses.

## Core ideas

- Any socket (usually a `SOCK_DGRAM` one) is a handle for interface `ioctl`s; the request is a
  `struct ifreq` naming the interface.
- `SIOCGIF*` reads (address, netmask, MAC, flags, index); `SIOCSIF*` writes and needs
  `CAP_NET_ADMIN`.
- Flags are a bit field: `IFF_UP` brings the interface up, `IFF_PROMISC` makes the NIC deliver frames
  not addressed to it.
- `getifaddrs` walks all addresses of all interfaces, including IPv6 and `AF_PACKET` (link-layer
  statistics), which the old `SIOCGIFCONF` cannot.
- Modern Linux tools use netlink instead of `ioctl`; see [05](../05-routing-tables-and-netlink/).

## Hands-on

| File | What it does |
|---|---|
| `ifinfo.c` | lists interfaces with `SIOCGIFCONF`, with MAC and IPv4 address (course-provided, M. Kalewski) |
| `ifaddrs.c` | walks `getifaddrs`: IPv4 with netmask and broadcast, IPv6, and link-layer entries |
| `ifsetup.c` | `./ifsetup IFACE IP NETMASK` sets the address and netmask and brings the interface up (course-provided, M. Kalewski) |
| `if_updown.c` | `./if_updown IFACE 0\|1` clears or sets `IFF_UP` |
| `if_promisc.c` | `./if_promisc IFACE 0\|1` clears or sets `IFF_PROMISC` |
| `test.sh` | configures a dummy interface with each program and checks the result with `ip` |

The setters need `CAP_NET_ADMIN`. In the course container (`make shell`), a dummy interface is a
safe target:

```bash
make
ip link add dummy0 type dummy
./ifsetup dummy0 10.2.0.1 255.255.255.0
./ifinfo
./if_promisc dummy0 1 && ip link show dummy0
make test
```

## Check yourself

1. Why does an `ioctl` on interfaces need a socket at all?
2. What will `ip link` show after `if_promisc eth0 1`? And `dmesg`?
3. Which information from `getifaddrs` can `SIOCGIFCONF` not give you?

## Further reading

- `man 7 netdevice`, `man 3 getifaddrs`
