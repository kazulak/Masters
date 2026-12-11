CFLAGS ?= -std=gnu11 -O2 -Wall -Wextra -Werror
PROGRAMS = udp_chat

all: $(PROGRAMS)

test: all
	./test.sh

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
