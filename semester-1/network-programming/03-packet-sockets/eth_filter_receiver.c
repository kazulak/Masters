/*
 * Prints DNS datagrams (UDP port 53, IPv4 or IPv6) seen on an interface, with
 * the filtering done in the kernel by a classic BPF program:
 *   eth_filter_receiver IFACE [COUNT]
 *
 * The program is the output of `tcpdump -dd udp port 53`. The kernel runs it on
 * every frame and passes only those for which it returns non-zero, so frames
 * that do not match are never copied to the process.
 *
 * The socket is opened with protocol 0, which receives nothing, and only bound
 * to all EtherTypes (ETH_P_ALL) after the filter is attached; otherwise frames
 * arriving in between would be delivered unfiltered.
 *
 * An ETH_P_ALL socket, like tcpdump's, also sees the frames this host sends,
 * marked PACKET_OUTGOING in sll_pkttype. They are skipped, so only datagrams
 * that arrive are printed. Needs CAP_NET_RAW.
 */
#include "eth.h"
#include <linux/filter.h>
#include <netinet/ip.h>
#include <netinet/ip6.h>
#include <netinet/udp.h>

static struct sock_filter dns_filter[] = {
    {0x28, 0, 0, 0x0000000c},  /* ldh [12]               EtherType */
    {0x15, 0, 6, 0x000086dd},  /* jeq #0x86dd            IPv6? */
    {0x30, 0, 0, 0x00000014},  /* ldb [20]               next header */
    {0x15, 0, 15, 0x00000011}, /* jeq #17                UDP? */
    {0x28, 0, 0, 0x00000036},  /* ldh [54]               source port */
    {0x15, 12, 0, 0x00000035}, /* jeq #53 */
    {0x28, 0, 0, 0x00000038},  /* ldh [56]               destination port */
    {0x15, 10, 11, 0x00000035},/* jeq #53 */
    {0x15, 0, 10, 0x00000800}, /* jeq #0x800             IPv4? */
    {0x30, 0, 0, 0x00000017},  /* ldb [23]               protocol */
    {0x15, 0, 8, 0x00000011},  /* jeq #17                UDP? */
    {0x28, 0, 0, 0x00000014},  /* ldh [20]               flags and fragment offset */
    {0x45, 6, 0, 0x00001fff},  /* jset #0x1fff           a later fragment: no ports */
    {0xb1, 0, 0, 0x0000000e},  /* ldxb 4*([14]&0xf)      IPv4 header length */
    {0x48, 0, 0, 0x0000000e},  /* ldh [x + 14]           source port */
    {0x15, 2, 0, 0x00000035},  /* jeq #53 */
    {0x48, 0, 0, 0x00000010},  /* ldh [x + 16]           destination port */
    {0x15, 0, 1, 0x00000035},  /* jeq #53 */
    {0x06, 0, 0, 0x00040000},  /* ret #262144            accept */
    {0x06, 0, 0, 0x00000000},  /* ret #0                 drop */
};

static void print_udp(const unsigned char *frame, size_t len)
{
    char src[INET6_ADDRSTRLEN], dst[INET6_ADDRSTRLEN];
    const struct udphdr *udp;
    uint16_t type = ntohs(((const struct ethhdr *)frame)->h_proto);
    if (type == ETH_P_IP && len >= ETH_HLEN + sizeof(struct iphdr)) {
        const struct iphdr *ip = (const struct iphdr *)(frame + ETH_HLEN);
        inet_ntop(AF_INET, &ip->saddr, src, sizeof src);
        inet_ntop(AF_INET, &ip->daddr, dst, sizeof dst);
        udp = (const struct udphdr *)((const unsigned char *)ip + 4 * ip->ihl);
    } else if (type == ETH_P_IPV6 && len >= ETH_HLEN + sizeof(struct ip6_hdr)) {
        const struct ip6_hdr *ip6 = (const struct ip6_hdr *)(frame + ETH_HLEN);
        inet_ntop(AF_INET6, &ip6->ip6_src, src, sizeof src);
        inet_ntop(AF_INET6, &ip6->ip6_dst, dst, sizeof dst);
        udp = (const struct udphdr *)(ip6 + 1);
    } else {
        return;
    }
    if ((const unsigned char *)(udp + 1) > frame + len)
        return;
    printf("%s UDP %s:%u -> %s:%u, %zu bytes\n", type == ETH_P_IP ? "IPv4" : "IPv6", src,
           ntohs(udp->source), dst, ntohs(udp->dest), len);
}

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s IFACE [COUNT]\n", argv[0]);
        return 2;
    }
    int count = argc == 3 ? atoi(argv[2]) : 0;
    int fd = socket(AF_PACKET, SOCK_RAW, 0);
    struct sock_fprog prog = {.len = sizeof dns_filter / sizeof dns_filter[0], .filter = dns_filter};
    if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_ATTACH_FILTER, &prog, sizeof prog) < 0) {
        perror("socket or SO_ATTACH_FILTER");
        return 1;
    }
    struct sockaddr_ll sll = {.sll_family = AF_PACKET, .sll_protocol = htons(ETH_P_ALL),
                              .sll_ifindex = (int)if_nametoindex(argv[1])};
    if (sll.sll_ifindex == 0 || bind(fd, (struct sockaddr *)&sll, sizeof sll) < 0) {
        perror(argv[1]);
        return 1;
    }
    printf("listening for UDP port 53 on %s\n", argv[1]);
    fflush(stdout);

    unsigned char frame[ETH_FRAME_LEN];
    for (int received = 0; count == 0 || received < count;) {
        struct sockaddr_ll from;
        socklen_t fromlen = sizeof from;
        ssize_t len = recvfrom(fd, frame, sizeof frame, 0, (struct sockaddr *)&from, &fromlen);
        if (len < 0) {
            perror("recvfrom");
            return 1;
        }
        if (from.sll_pkttype == PACKET_OUTGOING)
            continue;
        print_udp(frame, (size_t)len);
        fflush(stdout);
        received++;
    }
    close(fd);
    return 0;
}
