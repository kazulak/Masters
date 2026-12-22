CFLAGS ?= -std=gnu11 -O2 -Wall -Wextra -Werror
PROGRAMS = arping pcap_protocol_stats

all: $(PROGRAMS)

arping: LDLIBS = -lnet -lpcap
pcap_protocol_stats: LDLIBS = -lpcap

test: all
	./test.sh

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
