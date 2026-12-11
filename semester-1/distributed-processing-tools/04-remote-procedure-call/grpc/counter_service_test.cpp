// Calls the service's handlers directly from 8 threads, without the network.
//
// Over the network each call takes tens of microseconds and the window in which
// two unlocked updates can collide is a few nanoseconds, so the end-to-end test
// in test.sh rarely sees a lost update. Here the threads do nothing but update
// the counter, and without the mutex updates are lost in practically every run.
#include <cstdio>
#include <thread>
#include <vector>

#include "counter_service.h"

int main() {
    constexpr int threads = 8, calls = 200000;
    CounterService service;
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&service] {
            ServerContext context;
            counter::Amount one, reply;
            one.set_value(1);
            for (int i = 0; i < calls; i++)
                service.Increment(&context, &one, &reply);
        });
    for (auto& t : pool)
        t.join();

    ServerContext context;
    counter::Empty empty;
    counter::Amount value;
    service.Value(&context, &empty, &value);
    const int expected = threads * calls;
    if (value.value() != expected) {
        std::printf("FAIL %d threads x %d direct increments: expected %d, got %d\n",
                    threads, calls, expected, value.value());
        return 1;
    }
    std::printf("ok   %d threads x %d direct increments -> %d\n", threads, calls, expected);
    return 0;
}
