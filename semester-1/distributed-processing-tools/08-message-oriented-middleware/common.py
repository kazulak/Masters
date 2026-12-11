"""Shared helpers: the broker connection and a consumer loop that can stop.

The broker address comes from RABBITMQ_HOST (default localhost).
"""
import os
import sys

import pika


def connect() -> pika.BlockingConnection:
    host = os.environ.get("RABBITMQ_HOST", "localhost")
    return pika.BlockingConnection(pika.ConnectionParameters(host))


def consume(channel, queue: str, count: int | None, ack: bool) -> None:
    """Print messages from `queue` as "routing_key: body".

    Stops after `count` messages (None: run until Ctrl+C). With ack=True each
    message is acknowledged after it is printed, so a consumer that dies
    mid-message leaves it to be redelivered to another consumer.
    """
    print("ready", flush=True)
    received = 0
    try:
        for method, _props, body in channel.consume(queue, auto_ack=not ack):
            print(f"{method.routing_key}: {body.decode()}", flush=True)
            if ack:
                channel.basic_ack(method.delivery_tag)
            received += 1
            if count is not None and received >= count:
                break
    except KeyboardInterrupt:
        pass
    finally:
        channel.cancel()


def count_arg(args: list[str]) -> tuple[int | None, list[str]]:
    """Split an optional "--count N" off the command line."""
    if "--count" in args:
        i = args.index("--count")
        return int(args[i + 1]), args[:i] + args[i + 2:]
    return None, args


def usage(text: str) -> None:
    sys.stderr.write(f"usage: {text}\n")
    sys.exit(2)
