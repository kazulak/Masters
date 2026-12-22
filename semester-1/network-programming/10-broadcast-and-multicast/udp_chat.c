/*
 * A chat over UDP multicast or broadcast: udp_chat [-i IFACE] [-c COUNT] GROUP PORT
 *
 * Each line of standard input is sent to GROUP:PORT, and each datagram that
 * arrives on PORT is printed with its sender. GROUP is one of:
 *   - an IPv4 multicast address (224.0.0.0/4): the socket joins the group
 *     (IP_ADD_MEMBERSHIP) on IFACE, or on the interface the routing table picks;
 *   - an IPv6 multicast address (ff00::/8): IPV6_JOIN_GROUP. A link-local group
 *     (ff02::, ff12::) is ambiguous without -i;
 *   - an IPv4 broadcast address such as 10.10.0.255: SO_BROADCAST allows
 *     sending to it, and nothing has to be joined.
 *
 * Multicast copies of our own messages come back to us (IP_MULTICAST_LOOP is
 * on by default), so several chats on one machine hear each other. With -c the
 * program runs until it has received COUNT datagrams; without it, until the
 * end of standard input.
 */
#include <arpa/inet.h>
#include <net/if.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static void must(int rc, const char *what)
{
    if (rc < 0) {
        perror(what);
        exit(1);
    }
}

static void usage(const char *prog)
{
    fprintf(stderr, "usage: %s [-i IFACE] [-c COUNT] GROUP PORT\n", prog);
    exit(2);
}

int main(int argc, char **argv)
{
    const char *iface = NULL;
    int count = -1, opt, on = 1;
    while ((opt = getopt(argc, argv, "i:c:")) != -1) {
        switch (opt) {
        case 'i': iface = optarg; break;
        case 'c': count = atoi(optarg); break;
        default: usage(argv[0]);
        }
    }
    if (argc - optind != 2)
        usage(argv[0]);
    const char *group = argv[optind];
    int port = atoi(argv[optind + 1]);
    unsigned ifindex = iface ? if_nametoindex(iface) : 0;
    if (iface && ifindex == 0) {
        perror(iface);
        return 1;
    }

    struct sockaddr_storage dst;
    memset(&dst, 0, sizeof dst);
    socklen_t dstlen;
    int fd;
    struct sockaddr_in6 *d6 = (struct sockaddr_in6 *)&dst;
    struct sockaddr_in *d4 = (struct sockaddr_in *)&dst;
    if (inet_pton(AF_INET6, group, &d6->sin6_addr) == 1) {
        if (!IN6_IS_ADDR_MULTICAST(&d6->sin6_addr))
            usage(argv[0]);
        d6->sin6_family = AF_INET6;
        d6->sin6_port = htons(port);
        d6->sin6_scope_id = ifindex;
        dstlen = sizeof *d6;
        fd = socket(AF_INET6, SOCK_DGRAM, 0);
        must(fd, "socket");
        must(setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on), "SO_REUSEADDR");
        struct sockaddr_in6 any = {.sin6_family = AF_INET6, .sin6_port = htons(port),
                                   .sin6_addr = IN6ADDR_ANY_INIT};
        must(bind(fd, (struct sockaddr *)&any, sizeof any), "bind");
        struct ipv6_mreq mreq = {.ipv6mr_multiaddr = d6->sin6_addr, .ipv6mr_interface = ifindex};
        must(setsockopt(fd, IPPROTO_IPV6, IPV6_JOIN_GROUP, &mreq, sizeof mreq), "IPV6_JOIN_GROUP");
        if (ifindex)
            must(setsockopt(fd, IPPROTO_IPV6, IPV6_MULTICAST_IF, &ifindex, sizeof ifindex),
                 "IPV6_MULTICAST_IF");
    } else if (inet_pton(AF_INET, group, &d4->sin_addr) == 1) {
        d4->sin_family = AF_INET;
        d4->sin_port = htons(port);
        dstlen = sizeof *d4;
        fd = socket(AF_INET, SOCK_DGRAM, 0);
        must(fd, "socket");
        must(setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on), "SO_REUSEADDR");
        struct sockaddr_in any = {.sin_family = AF_INET, .sin_port = htons(port),
                                  .sin_addr.s_addr = htonl(INADDR_ANY)};
        must(bind(fd, (struct sockaddr *)&any, sizeof any), "bind");
        if (IN_MULTICAST(ntohl(d4->sin_addr.s_addr))) {
            struct ip_mreqn mreq = {.imr_multiaddr = d4->sin_addr, .imr_ifindex = (int)ifindex};
            must(setsockopt(fd, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mreq, sizeof mreq),
                 "IP_ADD_MEMBERSHIP");
            if (ifindex)
                must(setsockopt(fd, IPPROTO_IP, IP_MULTICAST_IF, &mreq, sizeof mreq),
                     "IP_MULTICAST_IF");
        } else {
            must(setsockopt(fd, SOL_SOCKET, SO_BROADCAST, &on, sizeof on), "SO_BROADCAST");
        }
    } else {
        usage(argv[0]);
    }
    printf("joined %s port %d\n", group, port);
    fflush(stdout);

    struct pollfd p[2] = {{.fd = STDIN_FILENO, .events = POLLIN}, {.fd = fd, .events = POLLIN}};
    char line[1024], buf[2048];
    int received = 0;
    while (count < 0 ? p[0].fd >= 0 : received < count) {
        if (poll(p, 2, -1) < 0) {
            perror("poll");
            return 1;
        }
        if (p[0].revents) {
            ssize_t n = read(STDIN_FILENO, line, sizeof line);
            if (n <= 0)
                p[0].fd = -1;                   /* end of input: only listen from now on */
            else if (sendto(fd, line, (size_t)n, 0, (struct sockaddr *)&dst, dstlen) < 0)
                perror("sendto");
        }
        if (p[1].revents) {
            struct sockaddr_storage from;
            socklen_t fromlen = sizeof from;
            ssize_t n = recvfrom(fd, buf, sizeof buf, 0, (struct sockaddr *)&from, &fromlen);
            if (n < 0) {
                perror("recvfrom");
                return 1;
            }
            char addr[INET6_ADDRSTRLEN];
            const void *a = from.ss_family == AF_INET
                                ? (const void *)&((struct sockaddr_in *)&from)->sin_addr
                                : (const void *)&((struct sockaddr_in6 *)&from)->sin6_addr;
            inet_ntop(from.ss_family, a, addr, sizeof addr);
            while (n > 0 && buf[n - 1] == '\n')
                n--;
            printf("%s: %.*s\n", addr, (int)n, buf);
            fflush(stdout);
            received++;
        }
    }
    close(fd);
    return 0;
}
