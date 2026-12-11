"""Send a log line with a severity: direct_producer.py SEVERITY MESSAGE...

A direct exchange delivers it to the queues bound with exactly that key.
"""
import sys

from common import connect, usage

if len(sys.argv) < 3:
    usage("direct_producer.py info|warning|error MESSAGE...")
severity, message = sys.argv[1], " ".join(sys.argv[2:])
with connect() as connection:
    channel = connection.channel()
    channel.exchange_declare(exchange="direct_logs", exchange_type="direct")
    channel.basic_publish(exchange="direct_logs", routing_key=severity, body=message.encode())
    print(f"sent {severity}: {message}")
