CFLAGS ?= -std=gnu11 -O2 -Wall -Wextra
TIRPC_CFLAGS := $(shell pkg-config --cflags libtirpc)
TIRPC_LIBS := $(shell pkg-config --libs libtirpc)
PYTHON ?= python3

all: server client

ledger.h: ledger.x
	rpcgen -h -o $@ $<
ledger_xdr.c: ledger.x
	rpcgen -c -o $@ $<
ledger_svc.c: ledger.x
	rpcgen -m -o $@ $<

# rpcgen output is old-style C; warnings are only enforced on our own files.
%.o: %.c ledger.h
	$(CC) $(CFLAGS) $(TIRPC_CFLAGS) $(if $(filter ledger_%,$<),-w,-Werror) -c -o $@ $<

server: server.o ledger_svc.o ledger_xdr.o
	$(CC) -o $@ $^ $(TIRPC_LIBS)
client: client.o ledger_xdr.o
	$(CC) -o $@ $^ $(TIRPC_LIBS)

test: all
	$(PYTHON) -m pytest -q test_semantics.py

experiment: all
	$(PYTHON) experiment.py

clean:
	rm -f server client *.o ledger.h ledger_xdr.c ledger_svc.c

.PHONY: all test experiment clean
