/*
 * ICMP echo over a raw socket: ping [-c COUNT] [-W TIMEOUT_MS] [-i INTERVAL_MS] ADDRESS
 *
 * Sends COUNT (default: until Ctrl+C) echo requests to an IPv4 ADDRESS.
 *
 * - Every raw ICMP socket receives every ICMP packet that arrives, so a reply
 *   is ours only if its identifier is our PID (low 16 bits) and its sequence
 *   number is the request we are waiting for; a late reply to an earlier
 *   request is reported and skipped.
 * - Each request waits at most TIMEOUT_MS (default 1000) for its reply.
 * - The round-trip time comes from CLOCK_MONOTONIC, read just before sendto.
 * - Ctrl+C only sets a flag; main prints the summary. printf and exit are not
 *   safe in a signal handler.
 *
 * Exit status: 0 if at least one reply arrived, 1 otherwise. Needs CAP_NET_RAW.
 */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/ip.h>
#include <netinet/ip_icmp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t stopped;

static void stop(int signo)
{
    (void)signo;
    stopped = 1;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* The Internet checksum (RFC 1071): one's complement of the one's-complement sum. */
static uint16_t checksum(const void *data, size_t len)
{
    const uint8_t *p = data;
    uint32_t sum = 0;
    for (; len > 1; p += 2, len -= 2)
        sum += (uint32_t)(p[0] << 8 | p[1]);
    if (len == 1)
        sum += (uint32_t)(p[0] << 8);
    while (sum >> 16)
        sum = (sum & 0xffff) + (sum >> 16);
    return htons((uint16_t)~sum);
}

static void usage(const char *prog)
{
    fprintf(stderr, "usage: %s [-c COUNT] [-W TIMEOUT_MS] [-i INTERVAL_MS] ADDRESS\n", prog);
    exit(2);
}

int main(int argc, char **argv)
{
    int count = 0, timeout = 1000, interval = 1000, opt;
    while ((opt = getopt(argc, argv, "c:W:i:")) != -1) {
        switch (opt) {
        case 'c': count = atoi(optarg); break;
        case 'W': timeout = atoi(optarg); break;
        case 'i': interval = atoi(optarg); break;
        default: usage(argv[0]);
        }
    }
    struct sockaddr_in to = {.sin_family = AF_INET};
    if (argc - optind != 1 || inet_pton(AF_INET, argv[optind], &to.sin_addr) != 1)
        usage(argv[0]);
    const char *target = argv[optind];

    int sfd = socket(AF_INET, SOCK_RAW, IPPROTO_ICMP);
    if (sfd < 0) {
        perror("socket");
        return 1;
    }
    struct sigaction sa = {.sa_handler = stop};       /* no SA_RESTART: poll returns EINTR */
    sigaction(SIGINT, &sa, NULL);

    struct {
        struct icmphdr hdr;
        char data[16];
    } req;
    memset(&req, 0, sizeof req);
    memcpy(req.data, "ping from a lab", 16);
    req.hdr.type = ICMP_ECHO;
    req.hdr.un.echo.id = htons((uint16_t)getpid());

    printf("PING %s: %zu data bytes\n", target, sizeof req.data);
    fflush(stdout);
    int sent = 0, received = 0;
    for (int seq = 1; !stopped && (count == 0 || seq <= count); seq++) {
        req.hdr.un.echo.sequence = htons((uint16_t)seq);
        req.hdr.checksum = 0;
        req.hdr.checksum = checksum(&req, sizeof req);
        double start = now_ms();
        if (sendto(sfd, &req, sizeof req, 0, (struct sockaddr *)&to, sizeof to) < 0) {
            perror("sendto");
            break;
        }
        sent++;

        int answered = 0;
        while (!answered && !stopped) {
            int left = (int)(start + timeout - now_ms());
            struct pollfd p = {.fd = sfd, .events = POLLIN};
            if (left <= 0 || poll(&p, 1, left) <= 0)
                break;                              /* timed out, or interrupted */
            char buf[1500];
            struct sockaddr_in from;
            socklen_t fromlen = sizeof from;
            ssize_t n = recvfrom(sfd, buf, sizeof buf, 0, (struct sockaddr *)&from, &fromlen);
            if (n < (ssize_t)sizeof(struct iphdr))
                continue;
            const struct iphdr *ip = (const struct iphdr *)buf;
            size_t hlen = 4u * ip->ihl;
            if ((size_t)n < hlen + sizeof(struct icmphdr) || from.sin_addr.s_addr != to.sin_addr.s_addr)
                continue;
            const struct icmphdr *rep = (const struct icmphdr *)(buf + hlen);
            if (rep->type != ICMP_ECHOREPLY || rep->un.echo.id != req.hdr.un.echo.id)
                continue;                           /* not a reply to this process */
            int rseq = ntohs(rep->un.echo.sequence);
            if (rseq != seq) {
                printf("late reply for icmp_seq=%d\n", rseq);
                continue;
            }
            printf("%zd bytes from %s: icmp_seq=%d ttl=%d time=%.3f ms\n", n - (ssize_t)hlen,
                   target, seq, ip->ttl, now_ms() - start);
            answered = 1;
        }
        if (answered)
            received++;
        else if (!stopped)
            printf("no reply for icmp_seq=%d within %d ms\n", seq, timeout);
        fflush(stdout);

        int pause = (int)(start + interval - now_ms());
        if (!stopped && (count == 0 || seq < count) && pause > 0)
            poll(NULL, 0, pause);
    }
    printf("--- %s ping statistics ---\n%d packets transmitted, %d received, %d%% packet loss\n",
           target, sent, received, sent ? (sent - received) * 100 / sent : 0);
    close(sfd);
    return received > 0 ? 0 : 1;
}
