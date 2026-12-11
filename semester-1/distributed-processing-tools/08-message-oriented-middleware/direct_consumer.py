"""Receive log lines of the given severities: direct_consumer.py SEVERITY... [--count N]

For example `direct_consumer.py warning error` binds its queue twice.
"""
import sys

from common import connect, consume, count_arg, usage

count, severities = count_arg(sys.argv[1:])
if not severities:
    usage("direct_consumer.py SEVERITY... [--count N]")
with connect() as connection:
    channel = connection.channel()
    channel.exchange_declare(exchange="direct_logs", exchange_type="direct")
    queue = channel.queue_declare(queue="", exclusive=True).method.queue
    for severity in severities:
        channel.queue_bind(exchange="direct_logs", queue=queue, routing_key=severity)
    consume(channel, queue, count, ack=False)
