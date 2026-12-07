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
| `ifinfo.c` | lists interfaces with `SIOCGIFCONF`, prints address and MAC (course-provided, M. Kalewski) |
| `if_updown.c` | `./if_updown <if> 0|1` toggles `IFF_UP` |
| `if_promisc.c` | `./if_promisc <if> 0|1` toggles `IFF_PROMISC` |
| `ifsetup.c` | sets address and netmask (course-provided, M. Kalewski) |
| `ifaddrs.c` | walks `getifaddrs` for IPv4, IPv6 and link-layer entries |

Linux only; the setters need root. Use a VM or a throwaway interface (`ip link add dummy0 type dummy`).

```bash
gcc -Wall ifaddrs.c -o ifaddrs && ./ifaddrs
```

## Check yourself

1. Why does an `ioctl` on interfaces need a socket at all?
2. What will `ip link` show after `if_promisc eth0 1`? And `dmesg`?
3. Which information from `getifaddrs` can `SIOCGIFCONF` not give you?

## Further reading

- `man 7 netdevice`, `man 3 getifaddrs`
