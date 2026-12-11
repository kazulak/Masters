// The Counter service, shared by counter_server.cpp and counter_service_test.cpp.
//
// The synchronous gRPC server runs handlers on a thread pool, so two requests
// can update the counter at the same time; a mutex makes each update atomic.
#pragma once

#include <grpcpp/grpcpp.h>

#include <mutex>

#include "counter.grpc.pb.h"

using grpc::ServerContext;
using grpc::Status;

class CounterService final : public counter::Counter::Service {
    std::mutex lock_;
    int32_t value_ = 0;

    Status add(int32_t delta, counter::Amount* reply) {
        std::lock_guard<std::mutex> guard(lock_);
        value_ += delta;
        reply->set_value(value_);
        return Status::OK;
    }

public:
    Status Increment(ServerContext*, const counter::Amount* req, counter::Amount* reply) override {
        return add(req->value(), reply);
    }
    Status Decrement(ServerContext*, const counter::Amount* req, counter::Amount* reply) override {
        return add(-req->value(), reply);
    }
    Status Value(ServerContext*, const counter::Empty*, counter::Amount* reply) override {
        std::lock_guard<std::mutex> guard(lock_);
        reply->set_value(value_);
        return Status::OK;
    }
};
