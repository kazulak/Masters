# Every target runs in the course image (Dockerfile) through compose.yaml, so the
# only requirement on the host is Docker with the Compose plugin.
#
#   make image   build the image
#   make build   build every topic and project
#   make test    run every test, with a RabbitMQ broker for topic 08
#   make shell   a shell in the image, with the broker running

COMPOSE ?= docker compose
DIRS = 01-posix-threads-and-monitors 02-java-concurrency 03-data-serialization \
       04-remote-procedure-call 05-distributed-objects 06-zeromq 07-distributed-monitor \
       08-message-oriented-middleware 09-tuple-spaces 10-ada-concurrency \
       projects/failure-semantics

image:
	$(COMPOSE) build dev

build:
	$(COMPOSE) run --rm --no-deps dev make in-image-build

test:
	$(COMPOSE) run --rm dev make in-image-test; status=$$?; $(COMPOSE) down; exit $$status

shell:
	$(COMPOSE) run --rm dev bash

# The targets below run inside the image.
in-image-build:
	set -e; for d in $(DIRS); do $(MAKE) -C $$d all; done

in-image-test:
	failed=""; for d in $(DIRS); do echo "== $$d"; $(MAKE) -C $$d test || failed="$$failed $$d"; done; \
	if [ -n "$$failed" ]; then echo "failed:$$failed"; exit 1; fi

.PHONY: image build test shell in-image-build in-image-test
