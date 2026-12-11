PYTHON ?= python3

all:

# Needs a broker: RABBITMQ_HOST (default localhost), see ../compose.yaml.
test:
	$(PYTHON) -m pytest -q test_patterns.py

.PHONY: all test
