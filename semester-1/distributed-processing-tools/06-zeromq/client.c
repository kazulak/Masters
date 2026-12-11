/* A client for each service of server.c.
 *
 *   client rep  ENDPOINT [COUNT]   send COUNT requests, print each reply
 *   client sub  ENDPOINT [COUNT]   print the next COUNT published messages
 *   client push ENDPOINT [COUNT]   send COUNT messages
 *
 * COUNT defaults to 3. A REQ socket that never gets its reply cannot send
 * again, so receives time out after 2 s and the client exits with status 1.
 * ZMQ_LINGER bounds how long close waits to deliver queued PUSH messages.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zmq.h>

#define MAX_MSG 256

static int fail(const char *what)
{
    fprintf(stderr, "%s: %s\n", what, zmq_strerror(zmq_errno()));
    return 1;
}

int main(int argc, char *argv[])
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s rep|sub|push ENDPOINT [COUNT]\n", argv[0]);
        return 2;
    }
    const char *kind = argv[1], *endpoint = argv[2];
    int count = argc > 3 ? atoi(argv[3]) : 3;
    int type = strcmp(kind, "rep") == 0 ? ZMQ_REQ
             : strcmp(kind, "sub") == 0 ? ZMQ_SUB
             : strcmp(kind, "push") == 0 ? ZMQ_PUSH : -1;
    if (type < 0) {
        fprintf(stderr, "unknown kind: %s\n", kind);
        return 2;
    }

    void *ctx = zmq_ctx_new();
    void *sock = zmq_socket(ctx, type);
    int timeout_ms = 2000, linger_ms = 1000;
    zmq_setsockopt(sock, ZMQ_RCVTIMEO, &timeout_ms, sizeof timeout_ms);
    zmq_setsockopt(sock, ZMQ_LINGER, &linger_ms, sizeof linger_ms);
    if (type == ZMQ_SUB)
        zmq_setsockopt(sock, ZMQ_SUBSCRIBE, "", 0);
    if (zmq_connect(sock, endpoint) != 0)
        return fail("connect");

    int status = 0;
    char buf[MAX_MSG], msg[64];
    for (int i = 1; i <= count && status == 0; i++) {
        int len = snprintf(msg, sizeof msg, "message %d", i);
        if (type != ZMQ_SUB && zmq_send(sock, msg, (size_t)len, 0) < 0) {
            status = fail("send");
        } else if (type != ZMQ_PUSH) {
            int n = zmq_recv(sock, buf, sizeof buf, 0);
            if (n < 0) status = fail("receive");
            else printf("%.*s\n", n > MAX_MSG ? MAX_MSG : n, buf);
        }
    }
    zmq_close(sock);
    zmq_ctx_destroy(ctx);
    return status;
}
