# Every target runs in the course image (Dockerfile) through compose.yaml, in a
# privileged container with its own network namespace, so the only requirement
# on the host is Docker with the Compose plugin.
#
#   make image   build the image
#   make build   build every topic
#   make test    run every test
#   make shell   a shell in the image

COMPOSE ?= docker compose
DIRS = 01-sockets-refresher 02-interface-configuration 03-packet-sockets \
       04-libpcap-and-libnet 05-routing-tables-and-netlink 06-raw-ip-sockets 07-sctp \
       08-ipv6-and-dual-stack 10-broadcast-and-multicast 11-application-protocols-with-libcurl

image:
	$(COMPOSE) build dev

build:
	$(COMPOSE) run --rm dev make in-image-build

test:
	$(COMPOSE) run --rm dev make in-image-test; status=$$?; $(COMPOSE) down; exit $$status

shell:
	$(COMPOSE) run --rm dev bash -c 'bash; $(OWN)'

# The targets below run inside the image, as root.
# OWN gives everything written under /work back to the owner of the folder.
OWN = chown -R "$$(stat -c %u:%g /work)" /work 2>/dev/null || true

in-image-build:
	status=0; for d in $(DIRS); do $(MAKE) -C $$d all || { status=1; break; }; done; \
	$(OWN); exit $$status

in-image-test:
	failed=""; for d in $(DIRS); do echo "== $$d"; $(MAKE) -C $$d test || failed="$$failed $$d"; done; \
	$(OWN); if [ -n "$$failed" ]; then echo "failed:$$failed"; exit 1; fi

.PHONY: image build test shell in-image-build in-image-test
