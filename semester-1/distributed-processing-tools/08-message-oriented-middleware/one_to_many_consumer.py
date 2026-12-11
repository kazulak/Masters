"""Receive every broadcast message: one_to_many_consumer.py [--count N]

Each consumer declares its own exclusive, server-named queue and binds it to
the fanout exchange, so each one receives every message.
"""
import sys

from common import connect, consume, count_arg

count, _ = count_arg(sys.argv[1:])
with connect() as connection:
    channel = connection.channel()
    channel.exchange_declare(exchange="broadcast", exchange_type="fanout")
    queue = channel.queue_declare(queue="", exclusive=True).method.queue
    channel.queue_bind(exchange="broadcast", queue=queue)
    consume(channel, queue, count, ack=False)
