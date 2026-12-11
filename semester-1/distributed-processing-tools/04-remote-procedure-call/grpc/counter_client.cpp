// gRPC client for counter.proto.
//
//   counter_client ADDRESS increment|decrement N [TIMES]   call TIMES times (default 1)
//   counter_client ADDRESS value
//   counter_client ADDRESS                                 read commands from stdin:
//                                                          "+ N", "- N", "value", "quit"
//
// Prints the value after the last call. Every call has a 2-second deadline;
// a failed call is reported with its status code and the exit status is 1.
#include <grpcpp/grpcpp.h>

#include <chrono>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

#include "counter.grpc.pb.h"

class Client {
    std::unique_ptr<counter::Counter::Stub> stub_;

    static void set_deadline(grpc::ClientContext& ctx) {
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(2));
    }
    static std::optional<int32_t> result(const grpc::Status& status, const counter::Amount& reply) {
        if (status.ok()) return reply.value();
        std::cerr << "call failed: code " << status.error_code() << ": " << status.error_message() << "\n";
        return std::nullopt;
    }

public:
    explicit Client(const std::string& address)
        : stub_(counter::Counter::NewStub(
              grpc::CreateChannel(address, grpc::InsecureChannelCredentials()))) {}

    std::optional<int32_t> change(const std::string& op, int32_t amount) {
        grpc::ClientContext ctx;
        set_deadline(ctx);
        counter::Amount req, reply;
        req.set_value(amount);
        grpc::Status status = op == "increment" ? stub_->Increment(&ctx, req, &reply)
                                                : stub_->Decrement(&ctx, req, &reply);
        return result(status, reply);
    }

    std::optional<int32_t> value() {
        grpc::ClientContext ctx;
        set_deadline(ctx);
        counter::Amount reply;
        return result(stub_->Value(&ctx, counter::Empty(), &reply), reply);
    }
};

static int interactive(Client& client) {
    std::string line;
    while (std::cout << "> " << std::flush, std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        int32_t n = 0;
        in >> cmd >> n;
        std::optional<int32_t> v;
        if (cmd == "+") v = client.change("increment", n);
        else if (cmd == "-") v = client.change("decrement", n);
        else if (cmd == "value") v = client.value();
        else if (cmd == "quit") break;
        else if (!cmd.empty()) { std::cout << "commands: + N, - N, value, quit\n"; continue; }
        if (v) std::cout << *v << "\n";
    }
    return 0;   // end of input or quit
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " ADDRESS [increment|decrement N [TIMES] | value]\n";
        return 2;
    }
    Client client(argv[1]);
    if (argc == 2) return interactive(client);

    std::string op = argv[2];
    std::optional<int32_t> v;
    if (op == "value") {
        v = client.value();
    } else if ((op == "increment" || op == "decrement") && argc >= 4) {
        int32_t amount = std::stoi(argv[3]);
        int times = argc > 4 ? std::stoi(argv[4]) : 1;
        for (int i = 0; i < times; i++)
            if (!(v = client.change(op, amount))) break;
    } else {
        std::cerr << "unknown command: " << op << "\n";
        return 2;
    }
    if (!v) return 1;
    std::cout << *v << "\n";
    return 0;
}
