/*
 * Three ways to serve IPv4 and IPv6 clients on one port:
 *   dualstack_server PORT dual|v6only|two [COUNT]
 *
 *   dual    one IPv6 socket with IPV6_V6ONLY off. IPv4 clients arrive on it as
 *           IPv4-mapped IPv6 addresses, ::ffff:a.b.c.d.
 *   v6only  one IPv6 socket with IPV6_V6ONLY on. IPv4 clients are refused.
 *   two     an IPv6-only socket and an IPv4 socket on the same port, both
 *           watched with poll(): each family arrives on its own socket.
 *
 * Each client is told the address it was seen from and disconnected. Stops
 * after COUNT clients (default: never). Without the option set explicitly the
 * system default applies: /proc/sys/net/ipv6/bindv6only.
 */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int listen_on(int family, int port, int v6only)
{
    int fd = socket(family, SOCK_STREAM, 0), on = 1;
    struct sockaddr_storage ss;
    memset(&ss, 0, sizeof ss);
    socklen_t len;
    if (family == AF_INET6) {
        struct sockaddr_in6 *a = (struct sockaddr_in6 *)&ss;
        a->sin6_family = AF_INET6;
        a->sin6_port = htons(port);
        a->sin6_addr = in6addr_any;
        len = sizeof *a;
    } else {
        struct sockaddr_in *a = (struct sockaddr_in *)&ss;
        a->sin_family = AF_INET;
        a->sin_port = htons(port);
        a->sin_addr.s_addr = htonl(INADDR_ANY);
        len = sizeof *a;
    }
    if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on) < 0 ||
        (family == AF_INET6 &&
         setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof v6only) < 0) ||
        bind(fd, (struct sockaddr *)&ss, len) < 0 || listen(fd, 16) < 0) {
        perror(family == AF_INET6 ? "IPv6 socket" : "IPv4 socket");
        exit(1);
    }
    return fd;
}

/* Accepts one client on fd and tells it how it was seen. */
static void serve(int fd)
{
    struct sockaddr_storage peer;
    socklen_t len = sizeof peer;
    int c = accept(fd, (struct sockaddr *)&peer, &len);
    if (c < 0) {
        perror("accept");
        return;
    }
    char addr[INET6_ADDRSTRLEN], line[128];
    const char *kind;
    if (peer.ss_family == AF_INET) {
        inet_ntop(AF_INET, &((struct sockaddr_in *)&peer)->sin_addr, addr, sizeof addr);
        kind = "IPv4 socket";
    } else {
        const struct in6_addr *a6 = &((struct sockaddr_in6 *)&peer)->sin6_addr;
        inet_ntop(AF_INET6, a6, addr, sizeof addr);
        kind = IN6_IS_ADDR_V4MAPPED(a6) ? "IPv6 socket, IPv4-mapped" : "IPv6 socket";
    }
    int n = snprintf(line, sizeof line, "you are %s (%s)\n", addr, kind);
    if (write(c, line, (size_t)n) != n)
        perror("write");
    printf("%s", line);
    fflush(stdout);
    close(c);
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 4 ||
        (strcmp(argv[2], "dual") && strcmp(argv[2], "v6only") && strcmp(argv[2], "two"))) {
        fprintf(stderr, "usage: %s PORT dual|v6only|two [COUNT]\n", argv[0]);
        return 2;
    }
    int port = atoi(argv[1]), count = argc == 4 ? atoi(argv[3]) : 0;
    struct pollfd p[2] = {{.fd = -1, .events = POLLIN}, {.fd = -1, .events = POLLIN}};
    p[0].fd = listen_on(AF_INET6, port, strcmp(argv[2], "dual") != 0);
    if (strcmp(argv[2], "two") == 0)
        p[1].fd = listen_on(AF_INET, port, 0);  /* allowed: the IPv6 socket is v6-only */
    printf("listening on port %d (%s)\n", port, argv[2]);
    fflush(stdout);

    for (int served = 0; count == 0 || served < count;) {
        if (poll(p, 2, -1) < 0) {
            perror("poll");
            return 1;
        }
        for (int i = 0; i < 2; i++)
            if (p[i].fd >= 0 && (p[i].revents & POLLIN)) {
                serve(p[i].fd);
                served++;
            }
    }
    return 0;
}
