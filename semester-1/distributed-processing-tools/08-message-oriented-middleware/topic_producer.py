"""Send a message with a dotted routing key: topic_producer.py KEY MESSAGE...

For example `topic_producer.py kern.critical "disk failing"`.
"""
import sys

from common import connect, usage

if len(sys.argv) < 3:
    usage("topic_producer.py KEY MESSAGE...")
key, message = sys.argv[1], " ".join(sys.argv[2:])
with connect() as connection:
    channel = connection.channel()
    channel.exchange_declare(exchange="topic_logs", exchange_type="topic")
    channel.basic_publish(exchange="topic_logs", routing_key=key, body=message.encode())
    print(f"sent {key}: {message}")
