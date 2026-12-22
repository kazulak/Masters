CFLAGS ?= -std=gnu11 -O2 -Wall -Wextra -Werror
PROGRAMS = ifinfo ifaddrs ifsetup if_updown if_promisc

all: $(PROGRAMS)

test: all
	./test.sh

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
