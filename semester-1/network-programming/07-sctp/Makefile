CFLAGS ?= -std=gnu11 -O2 -Wall -Wextra -Werror
LDLIBS = -lsctp
PROGRAMS = sctp_server sctp_client

all: $(PROGRAMS)

$(PROGRAMS): sctp_common.h

test: all
	./test.sh

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
