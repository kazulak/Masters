/*
 * A protocol-independent TCP client: getaddrinfo_client HOST PORT
 *
 * Resolves HOST with getaddrinfo, tries each address (IPv6 and IPv4) until one
 * connects, then copies standard input to the connection and the connection to
 * standard output. At the end of standard input it shuts down its sending
 * direction, so the server sees end of file and can still answer; the client
 * exits when the server closes. Diagnostics go to standard error.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <netdb.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int connect_to(const char *host, const char *port)
{
    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM}, *res;
    int err = getaddrinfo(host, port, &hints, &res);
    if (err != 0) {
        fprintf(stderr, "getaddrinfo: %s\n", gai_strerror(err));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        char name[NI_MAXHOST];
        getnameinfo(ai->ai_addr, ai->ai_addrlen, name, sizeof name, NULL, 0, NI_NUMERICHOST);
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd >= 0 && connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
            fprintf(stderr, "connected to %s\n", name);
            break;
        }
        fprintf(stderr, "%s: %s\n", name, strerror(errno));
        if (fd >= 0)
            close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s HOST PORT\n", argv[0]);
        return 2;
    }
    int sfd = connect_to(argv[1], argv[2]);
    if (sfd < 0)
        return 1;

    struct pollfd p[2] = {{.fd = STDIN_FILENO, .events = POLLIN}, {.fd = sfd, .events = POLLIN}};
    char buf[16384];
    for (;;) {
        if (poll(p, 2, -1) < 0) {
            if (errno == EINTR)
                continue;
            perror("poll");
            return 1;
        }
        if (p[0].revents) {
            ssize_t n = read(STDIN_FILENO, buf, sizeof buf);
            if (n <= 0) {                       /* end of input: no more to send */
                shutdown(sfd, SHUT_WR);
                p[0].fd = -1;
            } else if (send(sfd, buf, (size_t)n, MSG_NOSIGNAL) != n) {
                perror("send");
                return 1;
            }
        }
        if (p[1].revents) {
            ssize_t n = read(sfd, buf, sizeof buf);
            if (n < 0) {
                perror("read");
                return 1;
            }
            if (n == 0)                         /* the server closed */
                break;
            if (write(STDOUT_FILENO, buf, (size_t)n) != n) {
                perror("write");
                return 1;
            }
        }
    }
    close(sfd);
    return 0;
}
