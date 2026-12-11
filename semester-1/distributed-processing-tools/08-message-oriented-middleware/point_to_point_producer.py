"""Queue a number of tasks on a durable queue: point_to_point_producer.py [N]

Each task goes to exactly one consumer. The queue is durable and the messages
persistent, so they survive a broker restart.
"""
import sys

import pika

from common import connect

QUEUE = "tasks"

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
with connect() as connection:
    channel = connection.channel()
    channel.queue_declare(queue=QUEUE, durable=True)
    for i in range(1, n + 1):
        channel.basic_publish(
            exchange="", routing_key=QUEUE, body=f"task {i}".encode(),
            properties=pika.BasicProperties(delivery_mode=pika.DeliveryMode.Persistent))
        print(f"sent task {i}")
