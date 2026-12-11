/*
 * A TCP relay: tcp_forwarder LISTEN_PORT HOST PORT
 *
 * Accepts connections on LISTEN_PORT with one dual-stack socket (IPv6, with
 * IPv4 clients arriving as ::ffff:a.b.c.d), connects each one to HOST PORT
 * (resolved with getaddrinfo, IPv4 or IPv6), and copies bytes both ways until
 * both sides have finished. A child process serves each connection.
 *
 * When one side shuts down its sending direction, the relay passes that on
 * with shutdown(SHUT_WR) and keeps copying the other way, so a client can send
 * a request, signal that it has finished, and still read the whole reply.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int connect_to(const char *host, const char *port)
{
    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM}, *res;
    int err = getaddrinfo(host, port, &hints, &res);
    if (err != 0) {
        fprintf(stderr, "%s: %s\n", host, gai_strerror(err));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd >= 0 && connect(fd, ai->ai_addr, ai->ai_addrlen) == 0)
            break;
        if (fd >= 0)
            close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0)
        fprintf(stderr, "cannot connect to %s %s\n", host, port);
    return fd;
}

static int listen_on(int port)
{
    int fd = socket(AF_INET6, SOCK_STREAM, 0), on = 1, off = 0;
    struct sockaddr_in6 addr = {.sin6_family = AF_INET6, .sin6_port = htons(port),
                                .sin6_addr = IN6ADDR_ANY_INIT};
    if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on) < 0 ||
        setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &off, sizeof off) < 0 ||
        bind(fd, (struct sockaddr *)&addr, sizeof addr) < 0 || listen(fd, 16) < 0) {
        perror("listen socket");
        exit(1);
    }
    return fd;
}

static int write_all(int fd, const char *buf, size_t len)
{
    while (len > 0) {
        ssize_t n = write(fd, buf, len);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0)
            return -1;
        buf += n;
        len -= (size_t)n;
    }
    return 0;
}

/* Copy a -> b and b -> a until both directions have reached end of file. */
static void relay(int a, int b)
{
    int fds[2] = {a, b}, open_dirs = 2;
    struct pollfd p[2] = {{.fd = a, .events = POLLIN}, {.fd = b, .events = POLLIN}};
    char buf[16384];
    while (open_dirs > 0) {
        if (poll(p, 2, -1) < 0) {
            if (errno == EINTR)
                continue;
            return;
        }
        for (int i = 0; i < 2; i++) {
            if (p[i].fd < 0 || p[i].revents == 0)
                continue;
            ssize_t n = read(fds[i], buf, sizeof buf);
            if (n < 0 && errno == EINTR)
                continue;
            if (n < 0)
                return;                         /* reset: give up on both */
            if (n == 0) {                       /* this side finished sending */
                shutdown(fds[1 - i], SHUT_WR);
                p[i].fd = -1;
                open_dirs--;
            } else if (write_all(fds[1 - i], buf, (size_t)n) < 0) {
                return;
            }
        }
    }
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: %s LISTEN_PORT HOST PORT\n", argv[0]);
        return 2;
    }
    int listener = listen_on(atoi(argv[1]));
    signal(SIGCHLD, SIG_IGN);                   /* children are reaped automatically */
    printf("listening on [::]:%s, forwarding to %s %s\n", argv[1], argv[2], argv[3]);
    fflush(stdout);

    for (;;) {
        struct sockaddr_storage peer;
        socklen_t len = sizeof peer;
        int client = accept(listener, (struct sockaddr *)&peer, &len);
        if (client < 0) {
            if (errno != EINTR)
                perror("accept");
            continue;
        }
        char host[NI_MAXHOST], port[NI_MAXSERV];
        if (getnameinfo((struct sockaddr *)&peer, len, host, sizeof host, port, sizeof port,
                        NI_NUMERICHOST | NI_NUMERICSERV) == 0)
            printf("connection from [%s]:%s\n", host, port);
        fflush(stdout);

        pid_t pid = fork();
        if (pid == 0) {
            close(listener);
            int upstream = connect_to(argv[2], argv[3]);
            if (upstream >= 0)
                relay(client, upstream);
            _exit(upstream >= 0 ? 0 : 1);
        }
        if (pid < 0)
            perror("fork");
        close(client);
    }
}
