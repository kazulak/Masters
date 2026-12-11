CFLAGS ?= -std=gnu11 -O2 -Wall -Wextra -Werror
PROGRAMS = eth_sender eth_receiver eth_forwarder eth_filter_receiver

all: $(PROGRAMS)

$(PROGRAMS): eth.h

test: all
	./test.sh

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
