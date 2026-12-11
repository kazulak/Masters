"""A fault-injecting proxy for UDP and TCP on one port.

    proxy.py LISTEN_PORT TARGET_PORT [--seed S] [--lose-request P] [--lose-reply P]
             [--duplicate P] [--delay P MS]

Forwards 127.0.0.1:LISTEN_PORT to 127.0.0.1:TARGET_PORT, both UDP and TCP.

UDP, for each datagram:
  --lose-request P   drop a client-to-server datagram with probability P
  --lose-reply P     drop a server-to-client datagram with probability P
  --duplicate P      send a client-to-server datagram twice
  --delay P MS       hold a datagram for up to MS ms, so that later ones overtake it

TCP cannot lose one message and deliver the next, so the faults break the
connection instead. For each chunk the client sends:
  --lose-request P   close both connections without forwarding it
  --lose-reply P     forward it, then close both connections when the reply comes,
                     without forwarding the reply: the server has done the work, the
                     client never hears so

The decisions come from one random generator seeded with S, in the order the
messages arrive. On SIGTERM the proxy prints its counters as one JSON line.
"""
import argparse
import asyncio
import json
import random
import signal

TARGET = "127.0.0.1"


class Faults:
    def __init__(self, args: argparse.Namespace) -> None:
        self.rng = random.Random(args.seed)
        self.args = args
        self.counts = {k: 0 for k in ("requests", "replies", "requests_lost", "replies_lost",
                                      "duplicated", "delayed")}

    def chance(self, p: float) -> bool:
        return self.rng.random() < p


class UdpUpstream(asyncio.DatagramProtocol):
    """One per client address: talks to the server and relays its replies."""

    def __init__(self, proxy: "UdpProxy", client: tuple) -> None:
        self.proxy, self.client = proxy, client

    def datagram_received(self, data: bytes, addr: tuple) -> None:
        f = self.proxy.faults
        f.counts["replies"] += 1
        if f.chance(f.args.lose_reply):
            f.counts["replies_lost"] += 1
            return
        self.proxy.send_later(lambda: self.proxy.transport.sendto(data, self.client))


class UdpProxy(asyncio.DatagramProtocol):
    def __init__(self, faults: Faults, target_port: int) -> None:
        self.faults, self.target_port = faults, target_port
        self.upstreams: dict[tuple, asyncio.DatagramTransport] = {}

    def connection_made(self, transport) -> None:
        self.transport = transport

    def send_later(self, send) -> None:
        f = self.faults
        if f.args.delay and f.chance(f.args.delay[0]):
            f.counts["delayed"] += 1
            asyncio.get_running_loop().call_later(f.rng.uniform(0, f.args.delay[1]) / 1000, send)
        else:
            send()

    def datagram_received(self, data: bytes, client: tuple) -> None:
        asyncio.ensure_future(self.forward(data, client))

    async def forward(self, data: bytes, client: tuple) -> None:
        if client not in self.upstreams:
            loop = asyncio.get_running_loop()
            transport, _ = await loop.create_datagram_endpoint(
                lambda: UdpUpstream(self, client), remote_addr=(TARGET, self.target_port))
            self.upstreams[client] = transport
        upstream = self.upstreams[client]
        f = self.faults
        f.counts["requests"] += 1
        if f.chance(f.args.lose_request):
            f.counts["requests_lost"] += 1
            return
        copies = 2 if f.chance(f.args.duplicate) else 1
        f.counts["duplicated"] += copies - 1
        for _ in range(copies):
            self.send_later(lambda: upstream.sendto(data))


async def tcp_connection(faults: Faults, target_port: int,
                         client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter) -> None:
    try:
        server_r, server_w = await asyncio.open_connection(TARGET, target_port)
    except OSError:
        client_w.close()
        return
    cut_on_reply = asyncio.Event()

    def close_both() -> None:
        client_w.close()
        server_w.close()

    async def requests() -> None:
        while data := await client_r.read(65536):
            faults.counts["requests"] += 1
            if faults.chance(faults.args.lose_request):
                faults.counts["requests_lost"] += 1
                close_both()
                return
            if faults.chance(faults.args.lose_reply):
                cut_on_reply.set()
            server_w.write(data)
            await server_w.drain()
        close_both()

    async def replies() -> None:
        while data := await server_r.read(65536):
            faults.counts["replies"] += 1
            if cut_on_reply.is_set():
                faults.counts["replies_lost"] += 1
                close_both()
                return
            client_w.write(data)
            await client_w.drain()
        close_both()

    await asyncio.gather(requests(), replies(), return_exceptions=True)


async def main(args: argparse.Namespace) -> None:
    faults = Faults(args)
    loop = asyncio.get_running_loop()
    udp, _ = await loop.create_datagram_endpoint(lambda: UdpProxy(faults, args.target),
                                                 local_addr=(TARGET, args.listen))
    tcp = await asyncio.start_server(lambda r, w: tcp_connection(faults, args.target, r, w),
                                     TARGET, args.listen)
    stop = asyncio.Event()
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    loop.add_signal_handler(signal.SIGINT, stop.set)
    print(f"proxy 127.0.0.1:{args.listen} -> 127.0.0.1:{args.target}", flush=True)
    await stop.wait()
    udp.close()
    tcp.close()
    print(json.dumps(faults.counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("listen", type=int)
    parser.add_argument("target", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lose-request", type=float, default=0.0)
    parser.add_argument("--lose-reply", type=float, default=0.0)
    parser.add_argument("--duplicate", type=float, default=0.0)
    parser.add_argument("--delay", type=float, nargs=2, metavar=("P", "MS"))
    asyncio.run(main(parser.parse_args()))
