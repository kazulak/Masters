# Message-oriented middleware

> Part of [Distributed Processing Tools](../) · RabbitMQ: queues, exchanges and routing

## Why it matters

With a broker in the middle, senders and receivers no longer need to be up at the same time or
know each other's addresses. That decoupling in time and space is why message queues sit at the
centre of most large systems.

## Core ideas

In AMQP (RabbitMQ's model) a producer never sends to a queue directly. It publishes to an
**exchange**, and **bindings** decide which queues receive a copy:

| Exchange | Routing rule | Typical use |
|---|---|---|
| default (`''`) | to the queue named by the routing key | point-to-point work queue |
| `fanout` | to every bound queue | broadcast, publish-subscribe |
| `direct` | to queues bound with exactly this key | routing by severity |
| `topic` | to queues whose pattern matches (`*.error`, `kern.#`) | routing by several attributes |

- **Queuing** (one queue, several consumers) spreads work: each message goes to one consumer.
- **Publish-subscribe** (one queue per subscriber) copies each message to everyone.
- Acknowledgements, durable queues and persistent messages decide what survives a crash.

## Hands-on

| Files | Pattern |
|---|---|
| `point_to_point_producer.py`, `point_to_point_consumer.py` | one named queue |
| `one_to_many_producer.py`, `one_to_many_consumer.py` | `fanout` exchange |
| `direct_producer.py`, `direct_consumer_info.py`, `direct_consumer_error_warning.py` | `direct` exchange, routing by severity |
| `topic_producer.py`, `topic_consumer.py` | `topic` exchange |

```bash
docker run -d --name rabbitmq -p 5672:5672 -p 15672:15672 rabbitmq:3-management
pip install pika
python direct_consumer_error_warning.py warning error &
python direct_producer.py error "disk full"
```

The management UI is at <http://localhost:15672> (guest/guest).

## Check yourself

1. Start two `point_to_point_consumer.py` and send ten messages. How are they shared? Now do the
   same with `one_to_many`.
2. Which exchange type can emulate the other three?
3. A consumer crashes after receiving a message but before processing it. What decides whether the
   message is lost?

## Further reading

- RabbitMQ tutorials 1-5 (rabbitmq.com/tutorials)
- G. Hohpe, B. Woolf, *Enterprise Integration Patterns*, Addison-Wesley, 2003
