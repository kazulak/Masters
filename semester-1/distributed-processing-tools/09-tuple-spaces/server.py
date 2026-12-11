"""A tuple space server: server.py [ENDPOINT]   (default tcp://*:5570)

One thread and a ROUTER socket. A blocked in/rd is answered when a later out
brings a match, which ROUTER allows because it can reply to any client at any
time. Requests are JSON: {"op": "out"|"in"|"rd"|"inp"|"rdp", "tuple": [...]}.
Replies: {"tuple": [...]} or {"tuple": null}.
"""
import json
import sys

import zmq

import wire
from tuplespace import Space


def serve(endpoint: str) -> None:
    sock = zmq.Context.instance().socket(zmq.ROUTER)
    sock.bind(endpoint)
    space = Space()
    print(f"tuple space on {endpoint}", flush=True)
    while True:
        client, raw = sock.recv_multipart()
        req = json.loads(raw)
        op, fields = req["op"], wire.decode(req.get("tuple", []))

        def reply(t, client=client):
            body = {"tuple": None if t is None else wire.encode(t)}
            sock.send_multipart([client, json.dumps(body).encode()])

        if op == "out":
            space.out(fields)
            reply(fields)
        elif op in ("in", "rd"):
            space.request(fields, op == "in", reply)
        elif op in ("inp", "rdp"):
            reply(space.find(fields, op == "inp"))
        elif op == "stop":
            reply(None)
            break
        else:
            sock.send_multipart([client, json.dumps({"error": f"unknown op {op}"}).encode()])
    sock.close()


if __name__ == "__main__":
    serve(sys.argv[1] if len(sys.argv) > 1 else "tcp://*:5570")
