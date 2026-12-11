/*
 * ARP ping: arping [-c COUNT] [-w TIMEOUT_MS] [-i INTERVAL_MS] IFACE TARGET_IP
 *
 * Sends COUNT (default 3) ARP requests for TARGET_IP with libnet and waits up
 * to TIMEOUT_MS (default 1000) for each answer with libpcap.
 *
 * - A capture filter passes only ARP replies sent by TARGET_IP to this
 *   interface's address, so other traffic never reaches the program and a reply
 *   about another address is not taken for ours.
 * - The round-trip time comes from CLOCK_MONOTONIC. clock(3) measures the
 *   processor time of this process, which barely moves while it waits.
 * - Immediate mode delivers each packet as it arrives instead of when a buffer
 *   fills. A blocking read then has no timeout at all, so the handle is made
 *   non-blocking and the program waits with poll() for the time that is left.
 *
 * Exit status: 0 if at least one reply arrived, 1 if none did. Needs CAP_NET_RAW.
 */
#include <libnet.h>
#include <pcap.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

/* Offsets in an Ethernet frame carrying an ARP packet for IPv4 over Ethernet. */
enum { ARP_OPCODE = 14 + 6, ARP_SENDER_MAC = 14 + 8, ARP_SENDER_IP = 14 + 14, ARP_LEN = 14 + 28 };

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void usage(const char *prog)
{
    fprintf(stderr, "usage: %s [-c COUNT] [-w TIMEOUT_MS] [-i INTERVAL_MS] IFACE TARGET_IP\n", prog);
    exit(2);
}

int main(int argc, char **argv)
{
    int count = 3, timeout = 1000, interval = 1000, opt;
    while ((opt = getopt(argc, argv, "c:w:i:")) != -1) {
        switch (opt) {
        case 'c': count = atoi(optarg); break;
        case 'w': timeout = atoi(optarg); break;
        case 'i': interval = atoi(optarg); break;
        default: usage(argv[0]);
        }
    }
    if (argc - optind != 2 || count < 1 || timeout < 1)
        usage(argv[0]);
    const char *dev = argv[optind], *target_text = argv[optind + 1];

    char errbuf[LIBNET_ERRBUF_SIZE > PCAP_ERRBUF_SIZE ? LIBNET_ERRBUF_SIZE : PCAP_ERRBUF_SIZE];
    libnet_t *ln = libnet_init(LIBNET_LINK, dev, errbuf);
    if (ln == NULL) {
        fprintf(stderr, "libnet_init: %s\n", errbuf);
        return 1;
    }
    uint32_t src_ip = libnet_get_ipaddr4(ln);
    struct libnet_ether_addr *src_mac = libnet_get_hwaddr(ln);
    uint32_t target_ip = libnet_name2addr4(ln, (char *)target_text, LIBNET_DONT_RESOLVE);
    if (src_ip == (uint32_t)-1 || src_mac == NULL) {
        fprintf(stderr, "%s: no IPv4 or MAC address: %s\n", dev, libnet_geterror(ln));
        return 1;
    }
    if (target_ip == (uint32_t)-1) {
        fprintf(stderr, "invalid target address: %s\n", target_text);
        return 2;
    }
    char src_text[16];
    snprintf(src_text, sizeof src_text, "%s", libnet_addr2name4(src_ip, LIBNET_DONT_RESOLVE));

    pcap_t *pc = pcap_create(dev, errbuf);
    if (pc == NULL || pcap_set_snaplen(pc, 128) != 0 || pcap_set_immediate_mode(pc, 1) != 0 ||
        pcap_activate(pc) < 0 || pcap_setnonblock(pc, 1, errbuf) < 0) {
        fprintf(stderr, "pcap: %s\n", pc ? pcap_geterr(pc) : errbuf);
        return 1;
    }
    struct pollfd capture = {.fd = pcap_get_selectable_fd(pc), .events = POLLIN};
    char expr[128];
    struct bpf_program filter;
    snprintf(expr, sizeof expr, "arp[6:2] = 2 and arp src host %s and arp dst host %s",
             target_text, src_text);
    if (pcap_compile(pc, &filter, expr, 1, PCAP_NETMASK_UNKNOWN) < 0 ||
        pcap_setfilter(pc, &filter) < 0) {
        fprintf(stderr, "filter %s: %s\n", expr, pcap_geterr(pc));
        return 1;
    }
    pcap_freecode(&filter);

    printf("ARPING %s from %s %s\n", target_text, src_text, dev);
    fflush(stdout);
    static const uint8_t broadcast[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, unknown[6] = {0};
    int received = 0;
    for (int seq = 1; seq <= count; seq++) {
        libnet_clear_packet(ln);
        if (libnet_autobuild_arp(ARPOP_REQUEST, src_mac->ether_addr_octet, (uint8_t *)&src_ip,
                                 (uint8_t *)unknown, (uint8_t *)&target_ip, ln) == -1 ||
            libnet_autobuild_ethernet((uint8_t *)broadcast, ETHERTYPE_ARP, ln) == -1) {
            fprintf(stderr, "libnet: %s\n", libnet_geterror(ln));
            return 1;
        }
        double sent = now_ms();
        if (libnet_write(ln) == -1) {
            fprintf(stderr, "libnet_write: %s\n", libnet_geterror(ln));
            return 1;
        }

        int answered = 0;
        while (!answered) {
            double left = timeout - (now_ms() - sent);
            if (left <= 0)
                break;
            struct pcap_pkthdr *hdr;
            const u_char *pkt;
            int rc = pcap_next_ex(pc, &hdr, &pkt);
            if (rc < 0) {
                fprintf(stderr, "pcap_next_ex: %s\n", pcap_geterr(pc));
                return 1;
            }
            if (rc == 0) {                      /* nothing yet: wait for the rest of the time */
                poll(&capture, 1, (int)left + 1);
                continue;
            }
            if (hdr->caplen < ARP_LEN)
                continue;
            const u_char *mac = pkt + ARP_SENDER_MAC, *ip = pkt + ARP_SENDER_IP;
            printf("reply from %u.%u.%u.%u [%02x:%02x:%02x:%02x:%02x:%02x] seq=%d %.3f ms\n",
                   ip[0], ip[1], ip[2], ip[3], mac[0], mac[1], mac[2], mac[3], mac[4], mac[5],
                   seq, now_ms() - sent);
            answered = 1;
        }
        if (answered)
            received++;
        else
            printf("no reply for seq=%d within %d ms\n", seq, timeout);
        fflush(stdout);
        double next = sent + interval;
        if (seq < count && next > now_ms())
            usleep((useconds_t)((next - now_ms()) * 1000));
    }
    printf("%d requests, %d replies\n", count, received);
    pcap_close(pc);
    libnet_destroy(ln);
    return received > 0 ? 0 : 1;
}
