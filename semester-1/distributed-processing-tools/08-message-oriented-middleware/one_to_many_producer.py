"""Broadcast messages through a fanout exchange: one_to_many_producer.py [N]

Every queue bound to the exchange gets a copy; with no queue bound, the
messages are dropped.
"""
import sys

from common import connect

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
with connect() as connection:
    channel = connection.channel()
    channel.exchange_declare(exchange="broadcast", exchange_type="fanout")
    for i in range(1, n + 1):
        channel.basic_publish(exchange="broadcast", routing_key="", body=f"news {i}".encode())
        print(f"sent news {i}")
