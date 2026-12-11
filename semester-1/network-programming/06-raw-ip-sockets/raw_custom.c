/*
 * Datagrams of IP protocol 222, through raw sockets:
 *   raw_custom send DST MESSAGE    send MESSAGE as one datagram to DST
 *   raw_custom recv [COUNT]        print the datagrams that arrive
 *   raw_custom relay DST [COUNT]   pass the payload of each arriving datagram on to DST
 *
 * The kernel builds the IP header when sending. A raw socket receives the whole
 * IP datagram, header included, so the payload starts 4 * ihl bytes in. recv
 * and relay stop after COUNT datagrams (default: never).
 *
 * DST of a relay must be another machine: a datagram the relay sent to one of
 * its own addresses would arrive again and be relayed again, forever. Needs
 * CAP_NET_RAW.
 */
#include <arpa/inet.h>
#include <ctype.h>
#include <netinet/ip.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define IPPROTO_CUSTOM 222

static void usage(const char *prog)
{
    fprintf(stderr, "usage: %s send DST MESSAGE\n       %s recv [COUNT]\n"
                    "       %s relay DST [COUNT]\n", prog, prog, prog);
    exit(2);
}

static void parse_addr(const char *text, struct sockaddr_in *sin, const char *prog)
{
    memset(sin, 0, sizeof *sin);
    sin->sin_family = AF_INET;
    if (inet_pton(AF_INET, text, &sin->sin_addr) != 1)
        usage(prog);
}

int main(int argc, char **argv)
{
    if (argc < 2)
        usage(argv[0]);
    const char *mode = argv[1];
    struct sockaddr_in dst;
    int count = 0;
    if (strcmp(mode, "send") == 0 && argc == 4)
        parse_addr(argv[2], &dst, argv[0]);
    else if (strcmp(mode, "recv") == 0 && argc <= 3)
        count = argc == 3 ? atoi(argv[2]) : 0;
    else if (strcmp(mode, "relay") == 0 && (argc == 3 || argc == 4)) {
        parse_addr(argv[2], &dst, argv[0]);
        count = argc == 4 ? atoi(argv[3]) : 0;
    } else
        usage(argv[0]);

    int sfd = socket(AF_INET, SOCK_RAW, IPPROTO_CUSTOM);
    if (sfd < 0) {
        perror("socket");
        return 1;
    }
    if (strcmp(mode, "send") == 0) {
        size_t len = strlen(argv[3]);
        if (sendto(sfd, argv[3], len, 0, (struct sockaddr *)&dst, sizeof dst) != (ssize_t)len) {
            perror("sendto");
            return 1;
        }
        printf("sent %zu bytes to %s\n", len, argv[2]);
        return 0;
    }

    printf("%s: waiting for protocol %d\n", mode, IPPROTO_CUSTOM);
    fflush(stdout);
    char buf[65536];
    for (int done = 0; count == 0 || done < count; done++) {
        struct sockaddr_in from;
        socklen_t fromlen = sizeof from;
        ssize_t n = recvfrom(sfd, buf, sizeof buf, 0, (struct sockaddr *)&from, &fromlen);
        if (n < 0) {
            perror("recvfrom");
            return 1;
        }
        const struct iphdr *ip = (const struct iphdr *)buf;
        size_t hlen = 4u * ip->ihl;
        if ((size_t)n < sizeof *ip || (size_t)n < hlen) {
            done--;
            continue;
        }
        const char *data = buf + hlen;
        size_t len = (size_t)n - hlen;
        if (strcmp(mode, "relay") == 0) {
            if (sendto(sfd, data, len, 0, (struct sockaddr *)&dst, sizeof dst) < 0)
                perror("sendto");
            printf("relayed %zu bytes from %s to %s\n", len, inet_ntoa(from.sin_addr), argv[2]);
        } else {
            printf("from %s: ", inet_ntoa(from.sin_addr));
            for (size_t i = 0; i < len; i++)
                putchar(isprint((unsigned char)data[i]) ? data[i] : '.');
            printf("\n");
        }
        fflush(stdout);
    }
    close(sfd);
    return 0;
}
