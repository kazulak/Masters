CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
GRPC_FLAGS := $(shell pkg-config --cflags grpc++ protobuf)
GRPC_LIBS := $(shell pkg-config --libs grpc++ protobuf)
GENERATED = counter.pb.cc counter.pb.h counter.grpc.pb.cc counter.grpc.pb.h

all: counter_server counter_client counter_service_test

$(GENERATED): counter.proto
	protoc --cpp_out=. --grpc_out=. --plugin=protoc-gen-grpc=$(shell command -v grpc_cpp_plugin) $<

%.o: %.cc $(GENERATED)
	$(CXX) $(CXXFLAGS) $(GRPC_FLAGS) -c -o $@ $<
%.o: %.cpp $(GENERATED)
	$(CXX) $(CXXFLAGS) -Werror $(GRPC_FLAGS) -c -o $@ $<

counter_server: counter_server.o counter.pb.o counter.grpc.pb.o
	$(CXX) -o $@ $^ $(GRPC_LIBS)
counter_client: counter_client.o counter.pb.o counter.grpc.pb.o
	$(CXX) -o $@ $^ $(GRPC_LIBS)
counter_service_test: counter_service_test.o counter.pb.o counter.grpc.pb.o
	$(CXX) -pthread -o $@ $^ $(GRPC_LIBS)

counter_server.o counter_service_test.o: counter_service.h

test: all
	./counter_service_test
	./test.sh

clean:
	rm -f counter_server counter_client counter_service_test *.o $(GENERATED)

.PHONY: all test clean
