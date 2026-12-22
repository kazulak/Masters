CFLAGS ?= -std=gnu11 -O2 -Wall -Wextra -Werror
PROGRAMS = remote_ifconfig_server remote_ifconfig_client netlink_route_delete

all: $(PROGRAMS)

remote_ifconfig_server remote_ifconfig_client: ifrtinfo.h

test: all
	./test.sh

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
