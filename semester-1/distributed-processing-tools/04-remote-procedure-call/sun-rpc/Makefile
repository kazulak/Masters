CFLAGS ?= -O2 -Wall -Wextra
TIRPC_CFLAGS := $(shell pkg-config --cflags libtirpc)
TIRPC_LIBS := $(shell pkg-config --libs libtirpc)
GENERATED = counter.h counter_clnt.c counter_svc.c

all: counter_server counter_client

counter.h: counter.x
	rpcgen -h -o $@ $<
counter_clnt.c: counter.x
	rpcgen -l -o $@ $<
counter_svc.c: counter.x
	rpcgen -s udp -s tcp -o $@ $<

# rpcgen output is old-style C; warnings are only enforced on our own files.
%.o: %.c counter.h
	$(CC) $(CFLAGS) $(TIRPC_CFLAGS) $(if $(filter counter_clnt.c counter_svc.c,$<),-w,-Werror) -c -o $@ $<

counter_server: counter_server.o counter_svc.o
	$(CC) -o $@ $^ $(TIRPC_LIBS)
counter_client: counter_client.o counter_clnt.o
	$(CC) -o $@ $^ $(TIRPC_LIBS)

test: all
	./test.sh

clean:
	rm -f counter_server counter_client *.o $(GENERATED)

.PHONY: all test clean
