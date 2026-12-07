# Routing tables and netlink

> Part of [Network Programming](../) · changing addresses and routes from C, the old way and the new way

## Why it matters

Routing decides where every packet goes. On Linux the routing table is changed either through the
old `ioctl` interface or through **netlink**, the message-based interface `ip route` uses. Netlink
is also how the kernel reports changes back to user space.

## Core ideas

- `ioctl(SIOCADDRT)` with a `struct rtentry`: simple, IPv4-only, no way to read the table back.
- **rtnetlink** is a socket (`AF_NETLINK`, `NETLINK_ROUTE`) that carries messages:
  `nlmsghdr` + `rtmsg` + a list of attributes (`RTA_DST`, `RTA_GATEWAY`, `RTA_OIF`).
  `RTM_NEWROUTE`, `RTM_DELROUTE` and `RTM_GETROUTE` add, delete and dump routes.
- The kernel answers with an `NLMSG_ERROR` carrying 0 or an errno, so always ask for an ack
  (`NLM_F_ACK`).

## Hands-on

| File | What it does |
|---|---|
| `remote_ifconfig_server.c` | receives configuration requests in custom `0x8888` frames and applies them: interface address and up (`SIOCSIFADDR`, `SIOCSIFFLAGS`) and routes (`SIOCADDRT`) |
| `netlink_route_delete.c` | `./netlink_route_delete <dst> <prefix> <gw> <if>` removes a route with `RTM_DELROUTE` |

Run as root in a VM or network namespace; compare with `ip route` before and after.

## Check yourself

1. What can netlink do that `SIOCADDRT` cannot?
2. The remote configuration server applies whatever arrives on the wire. What is the security
   problem, and how would you fix it?
3. Extend `netlink_route_delete.c` into a route dump with `RTM_GETROUTE` and `NLM_F_DUMP`.

## Further reading

- `man 7 netlink`, `man 7 rtnetlink`
- RFC 3549, *Linux Netlink as an IP Services Protocol*
