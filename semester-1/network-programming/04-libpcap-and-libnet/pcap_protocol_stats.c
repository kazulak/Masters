/*
 * Counts captured packets by protocol:
 *   pcap_protocol_stats [-c COUNT] IFACE     live, until COUNT packets or Ctrl+C
 *   pcap_protocol_stats -r FILE              from a capture file (tcpdump -w)
 *
 * Ctrl+C or SIGTERM ends a live capture. The signal handler only calls
 * pcap_breakloop, which is safe in a handler; printf and exit are not, so the
 * counts are printed after pcap_loop returns.
 */
#include <arpa/inet.h>
#include <linux/if_ether.h>
#include <netinet/ip.h>
#include <pcap.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static pcap_t *pc;

static struct {
    unsigned long arp, ipv4, icmp, tcp, udp, ipv4_other, ipv6, other, total;
} n;

static void stop(int signo)
{
    (void)signo;
    pcap_breakloop(pc);
}

static void count_packet(u_char *user, const struct pcap_pkthdr *h, const u_char *bytes)
{
    (void)user;
    n.total++;
    if (h->caplen < ETH_HLEN) {
        n.other++;
        return;
    }
    switch (ntohs(((const struct ethhdr *)bytes)->h_proto)) {
    case ETH_P_ARP:
        n.arp++;
        break;
    case ETH_P_IPV6:
        n.ipv6++;
        break;
    case ETH_P_IP:
        n.ipv4++;
        if (h->caplen < ETH_HLEN + sizeof(struct iphdr)) {
            n.ipv4_other++;
            break;
        }
        switch (((const struct iphdr *)(bytes + ETH_HLEN))->protocol) {
        case IPPROTO_ICMP: n.icmp++; break;
        case IPPROTO_TCP: n.tcp++; break;
        case IPPROTO_UDP: n.udp++; break;
        default: n.ipv4_other++;
        }
        break;
    default:
        n.other++;
    }
}

int main(int argc, char **argv)
{
    char errbuf[PCAP_ERRBUF_SIZE];
    const char *file = NULL;
    int count = -1, opt;
    while ((opt = getopt(argc, argv, "c:r:")) != -1) {
        switch (opt) {
        case 'c': count = atoi(optarg); break;
        case 'r': file = optarg; break;
        default: goto usage;
        }
    }
    if ((file == NULL) == (argc - optind != 1)) {
usage:
        fprintf(stderr, "usage: %s [-c COUNT] IFACE\n       %s -r FILE\n", argv[0], argv[0]);
        return 2;
    }

    if (file != NULL) {
        pc = pcap_open_offline(file, errbuf);
        if (pc == NULL) {
            fprintf(stderr, "%s\n", errbuf);
            return 1;
        }
    } else {
        pc = pcap_create(argv[optind], errbuf);
        if (pc == NULL || pcap_set_promisc(pc, 1) != 0 || pcap_set_snaplen(pc, 256) != 0 ||
            pcap_set_immediate_mode(pc, 1) != 0 || pcap_activate(pc) < 0) {
            fprintf(stderr, "pcap: %s\n", pc ? pcap_geterr(pc) : errbuf);
            return 1;
        }
        struct sigaction sa = {.sa_handler = stop};
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
        printf("capturing on %s\n", argv[optind]);
        fflush(stdout);
    }

    if (pcap_loop(pc, count, count_packet, NULL) == PCAP_ERROR) {
        fprintf(stderr, "pcap_loop: %s\n", pcap_geterr(pc));
        return 1;
    }
    printf("ARP        %lu\nIPv4       %lu\n  ICMP     %lu\n  TCP      %lu\n  UDP      %lu\n"
           "  other    %lu\nIPv6       %lu\nother      %lu\ntotal      %lu\n",
           n.arp, n.ipv4, n.icmp, n.tcp, n.udp, n.ipv4_other, n.ipv6, n.other, n.total);
    pcap_close(pc);
    return 0;
}
