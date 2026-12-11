"""Runs each producer-consumer pair against a live broker (RABBITMQ_HOST)."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def start_consumer(*args: str) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, *args], cwd=HERE, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert proc.stdout.readline().strip() == "ready", "consumer did not start"
    return proc


def run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=HERE, check=True, capture_output=True, timeout=30)


def lines(proc: subprocess.Popen) -> list[str]:
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0, out
    return out.splitlines()


@pytest.fixture(autouse=True)
def empty_task_queue():
    run("-c", "from common import connect\n"
              "with connect() as c:\n"
              "    ch = c.channel(); ch.queue_declare('tasks', durable=True); ch.queue_purge('tasks')")


def test_point_to_point_splits_tasks_between_consumers():
    a = start_consumer("point_to_point_consumer.py", "--count", "5")
    b = start_consumer("point_to_point_consumer.py", "--count", "5")
    run("point_to_point_producer.py", "10")
    got = lines(a) + lines(b)
    assert sorted(got) == sorted(f"tasks: task {i}" for i in range(1, 11))


def test_fanout_gives_every_consumer_a_copy():
    consumers = [start_consumer("one_to_many_consumer.py", "--count", "3") for _ in range(3)]
    run("one_to_many_producer.py", "3")
    for c in consumers:
        assert lines(c) == [": news 1", ": news 2", ": news 3"]


def test_direct_routes_by_exact_key():
    errors = start_consumer("direct_consumer.py", "error", "--count", "1")
    everything = start_consumer("direct_consumer.py", "info", "warning", "error", "--count", "3")
    run("direct_producer.py", "info", "started")
    run("direct_producer.py", "warning", "disk 80% full")
    run("direct_producer.py", "error", "disk full")
    assert lines(errors) == ["error: disk full"]
    assert lines(everything) == ["info: started", "warning: disk 80% full", "error: disk full"]


def test_topic_routes_by_pattern():
    critical = start_consumer("topic_consumer.py", "*.critical", "--count", "1")
    kernel = start_consumer("topic_consumer.py", "kern.#", "--count", "2")
    run("topic_producer.py", "kern.info", "boot")
    run("topic_producer.py", "app.critical", "out of memory")
    run("topic_producer.py", "kern.disk.critical", "disk failing")
    assert lines(critical) == ["app.critical: out of memory"]
    assert lines(kernel) == ["kern.info: boot", "kern.disk.critical: disk failing"]
