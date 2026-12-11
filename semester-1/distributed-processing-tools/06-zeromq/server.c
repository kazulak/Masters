/* Three ZeroMQ services, each in its own process:
 *
 *   REP  on port 5610   replies "echo: <request>" to every request
 *   PUB  on port 6010   publishes "tick N" every 200 ms
 *   PULL on port 6015   prints every message it receives
 *
 *   server [REP_PORT PUB_PORT PULL_PORT]
 *
 * zmq_recv() copies at most the buffer size and does not add a terminating
 * NUL; its return value is the full message length, so every message is
 * printed with "%.*s" and a length clamped to the buffer.
 */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include <zmq.h>

#define MAX_MSG 256

static void *must_bind(void *ctx, int type, const char *port)
{
    char endpoint[64];
    snprintf(endpoint, sizeof endpoint, "tcp://*:%s", port);
    void *sock = zmq_socket(ctx, type);
    if (sock == NULL || zmq_bind(sock, endpoint) != 0) {
        fprintf(stderr, "bind %s: %s\n", endpoint, zmq_strerror(zmq_errno()));
        exit(1);
    }
    return sock;
}

static int clamp(int n) { return n > MAX_MSG ? MAX_MSG : n; }

static void rep_service(const char *port)
{
    void *ctx = zmq_ctx_new();
    void *sock = must_bind(ctx, ZMQ_REP, port);
    char req[MAX_MSG], reply[MAX_MSG + 8];
    for (;;) {
        int n = zmq_recv(sock, req, sizeof req, 0);
        if (n < 0) break;
        int len = snprintf(reply, sizeof reply, "echo: %.*s", clamp(n), req);
        if (zmq_send(sock, reply, (size_t)len, 0) < 0) break;
    }
    zmq_close(sock);
    zmq_ctx_destroy(ctx);
}

static void pub_service(const char *port)
{
    void *ctx = zmq_ctx_new();
    void *sock = must_bind(ctx, ZMQ_PUB, port);
    char msg[32];
    for (int tick = 0;; tick++) {
        int len = snprintf(msg, sizeof msg, "tick %d", tick);
        if (zmq_send(sock, msg, (size_t)len, 0) < 0) break;
        usleep(200 * 1000);
    }
    zmq_close(sock);
    zmq_ctx_destroy(ctx);
}

static void pull_service(const char *port)
{
    void *ctx = zmq_ctx_new();
    void *sock = must_bind(ctx, ZMQ_PULL, port);
    char msg[MAX_MSG];
    for (;;) {
        int n = zmq_recv(sock, msg, sizeof msg, 0);
        if (n < 0) break;
        printf("pulled: %.*s\n", clamp(n), msg);
        fflush(stdout);
    }
    zmq_close(sock);
    zmq_ctx_destroy(ctx);
}

static pid_t children[3];

static void stop(int sig)
{
    for (int i = 0; i < 3; i++)
        if (children[i] > 0) kill(children[i], sig);
}

int main(int argc, char *argv[])
{
    const char *ports[3] = {"5610", "6010", "6015"};
    if (argc == 4) {
        ports[0] = argv[1]; ports[1] = argv[2]; ports[2] = argv[3];
    } else if (argc != 1) {
        fprintf(stderr, "usage: %s [REP_PORT PUB_PORT PULL_PORT]\n", argv[0]);
        return 2;
    }
    void (*services[3])(const char *) = {rep_service, pub_service, pull_service};
    for (int i = 0; i < 3; i++) {
        children[i] = fork();
        if (children[i] < 0) { perror("fork"); stop(SIGTERM); return 1; }
        if (children[i] == 0) { services[i](ports[i]); _exit(0); }
    }
    signal(SIGINT, stop);
    signal(SIGTERM, stop);
    fprintf(stderr, "REP on %s, PUB on %s, PULL on %s\n", ports[0], ports[1], ports[2]);
    while (wait(NULL) > 0)
        ;
    return 0;
}
