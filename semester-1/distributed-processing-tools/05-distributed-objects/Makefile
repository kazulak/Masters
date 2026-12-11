JAVAC ?= javac
JAVA ?= java

all: build/counter/CounterServer.class build/buffer/BufferServer.class

build/counter/CounterServer.class: rmi-counter/*.java
	$(JAVAC) -d build/counter $^
build/buffer/BufferServer.class: rmi-buffer/*.java
	$(JAVAC) -d build/buffer $^

test: all
	./test.sh

clean:
	rm -rf build

.PHONY: all test clean
