CFLAGS ?= -std=c11 -O2 -Wall -Wextra
TIRPC_CFLAGS := $(shell pkg-config --cflags libtirpc)
TIRPC_LIBS := $(shell pkg-config --libs libtirpc)
# rpcgen writes K&R-style code with unused variables; only our own file gets -Werror.

all: students

students.h: students.x
	rpcgen -h -o $@ $<

students_xdr.c: students.x
	rpcgen -c -o $@ $<

main.o: main.c students.h
	$(CC) $(CFLAGS) -Werror $(TIRPC_CFLAGS) -c -o $@ $<

students_xdr.o: students_xdr.c students.h
	$(CC) $(CFLAGS) -Wno-unused $(TIRPC_CFLAGS) -c -o $@ $<

students: main.o students_xdr.o
	$(CC) -o $@ $^ $(TIRPC_LIBS)

test: students
	./students /tmp/students.dat

clean:
	rm -f students students.h students_xdr.c *.o students.dat

.PHONY: all test clean
