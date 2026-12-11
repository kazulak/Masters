"""Take tasks from the durable queue: point_to_point_consumer.py [--count N]

prefetch_count=1 gives each consumer one unacknowledged task at a time, so
work goes to whichever consumer is free instead of strictly in turn.
"""
import sys

from common import connect, consume, count_arg

count, _ = count_arg(sys.argv[1:])
with connect() as connection:
    channel = connection.channel()
    channel.queue_declare(queue="tasks", durable=True)
    channel.basic_qos(prefetch_count=1)
    consume(channel, "tasks", count, ack=True)
