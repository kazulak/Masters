// gRPC server for counter.proto.
//
//   counter_server [ADDRESS]      default 0.0.0.0:50051
#include <grpcpp/grpcpp.h>

#include <iostream>
#include <string>

#include "counter_service.h"

int main(int argc, char** argv) {
    std::string address = argc > 1 ? argv[1] : "0.0.0.0:50051";
    CounterService service;
    grpc::ServerBuilder builder;
    builder.AddListeningPort(address, grpc::InsecureServerCredentials());
    builder.RegisterService(&service);
    std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
    if (!server) {
        std::cerr << "cannot listen on " << address << "\n";
        return 1;
    }
    std::cerr << "listening on " << address << "\n";
    server->Wait();
}
