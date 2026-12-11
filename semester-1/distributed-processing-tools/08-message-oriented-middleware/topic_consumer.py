"""Receive messages whose key matches a pattern: topic_consumer.py PATTERN... [--count N]

In a pattern, * matches one word and # matches zero or more words:
"kern.*" matches "kern.critical", "#.critical" matches "a.b.critical".
"""
import sys

from common import connect, consume, count_arg, usage

count, patterns = count_arg(sys.argv[1:])
if not patterns:
    usage("topic_consumer.py PATTERN... [--count N]")
with connect() as connection:
    channel = connection.channel()
    channel.exchange_declare(exchange="topic_logs", exchange_type="topic")
    queue = channel.queue_declare(queue="", exclusive=True).method.queue
    for pattern in patterns:
        channel.queue_bind(exchange="topic_logs", queue=queue, routing_key=pattern)
    consume(channel, queue, count, ack=False)
