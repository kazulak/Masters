CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
CPPFLAGS += -D_DEFAULT_SOURCE
LDLIBS = -lzmq
PROGRAMS = server client

all: $(PROGRAMS)

test: all
	./test.sh

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
