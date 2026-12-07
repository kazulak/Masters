# Packet sockets

> Part of [Network Programming](../) · sending and receiving raw Ethernet frames with `PF_PACKET`

## Why it matters

A packet socket hands you whole link-layer frames: the layer where ARP, custom protocols and
sniffers live. It is also where you meet BPF, the in-kernel filter that tcpdump and eBPF grew from.

## Core ideas

- `socket(PF_PACKET, SOCK_RAW, htons(proto))` delivers frames whose EtherType is `proto`
  (`ETH_P_ALL` for everything). `SOCK_DGRAM` strips the Ethernet header for you.
- `struct sockaddr_ll` selects the interface (`sll_ifindex`, from `SIOCGIFINDEX`) and, when
  sending, the destination MAC.
- The labs use an unassigned EtherType, `0x8888`, so the custom frames do not disturb real traffic.
- A **classic BPF** program attached with `SO_ATTACH_FILTER` runs in the kernel and drops frames
  before they are copied to user space.

```text
| dst MAC (6) | src MAC (6) | EtherType 0x8888 (2) | payload (46-1500) |
```

## Hands-on

| File | What it does |
|---|---|
| `eth_receiver.c` | `./eth_receiver <if>` prints every `0x8888` frame |
| `eth_send_receive.c` | `./eth_send_receive <if> <dst-mac>` sends and receives `0x8888` frames |
| `eth_filter_receiver.c` | the receiver with a classic BPF filter attached |

Run as root on two machines (or two network namespaces joined by a veth pair).

## Check yourself

1. The filter in `eth_filter_receiver.c` is described as matching DNS over UDP, but the socket only
   receives EtherType `0x8888`. What does the program actually receive?
2. Why must Ethernet payloads be at least 46 bytes, and who pads them?
3. What changes if you open the socket with `SOCK_DGRAM` instead of `SOCK_RAW`?

## Further reading

- `man 7 packet`
- S. McCanne, V. Jacobson, *The BSD Packet Filter*, USENIX 1993
