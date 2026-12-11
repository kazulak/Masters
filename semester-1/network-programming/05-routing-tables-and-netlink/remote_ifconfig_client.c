/*
 * Sends one request to remote_ifconfig_server:
 *   remote_ifconfig_client IFACE SERVER_MAC address IFNAME IP
 *   remote_ifconfig_client IFACE SERVER_MAC route DST NETMASK GATEWAY
 *   remote_ifconfig_client IFACE SERVER_MAC short
 *
 * The request is a struct ifrtinfo (ifrtinfo.h) in an Ethernet frame of
 * EtherType 0x8888, sent out of IFACE to SERVER_MAC. "short" sends a frame
 * too short to hold a request, which the server must ignore. Needs CAP_NET_RAW.
 */
#include <arpa/inet.h>
#include <linux/if_ether.h>
#include <linux/if_packet.h>
#include <net/if.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include "ifrtinfo.h"

static int set_inet(struct sockaddr_in *sin, const char *text)
{
    memset(sin, 0, sizeof *sin);
    sin->sin_family = AF_INET;
    return inet_pton(AF_INET, text, &sin->sin_addr) == 1 ? 0 : -1;
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "usage: %s IFACE SERVER_MAC address IFNAME IP\n"
            "       %s IFACE SERVER_MAC route DST NETMASK GATEWAY\n"
            "       %s IFACE SERVER_MAC short\n", prog, prog, prog);
    exit(2);
}

int main(int argc, char **argv)
{
    unsigned char dst[ETH_ALEN], frame[ETH_FRAME_LEN];
    char extra;
    if (argc < 4 || sscanf(argv[2], "%hhx:%hhx:%hhx:%hhx:%hhx:%hhx%c", &dst[0], &dst[1], &dst[2],
                           &dst[3], &dst[4], &dst[5], &extra) != 6)
        usage(argv[0]);

    struct ifrtinfo iri;
    memset(&iri, 0, sizeof iri);
    size_t payload = sizeof iri;
    if (strcmp(argv[3], "address") == 0 && argc == 6 && strlen(argv[4]) < IFNAMSIZ &&
        set_inet(&iri.iri_iaddr, argv[5]) == 0) {
        iri.iri_type = IRI_T_ADDRESS;
        strcpy(iri.iri_iname, argv[4]);
    } else if (strcmp(argv[3], "route") == 0 && argc == 7 && set_inet(&iri.iri_rtdst, argv[4]) == 0 &&
               set_inet(&iri.iri_rtmsk, argv[5]) == 0 && set_inet(&iri.iri_rtgip, argv[6]) == 0) {
        iri.iri_type = IRI_T_ROUTE;
    } else if (strcmp(argv[3], "short") == 0 && argc == 4) {
        payload = 8;
    } else {
        usage(argv[0]);
    }

    int sfd = socket(AF_PACKET, SOCK_RAW, htons(ETH_P_CUSTOM));
    struct ifreq ifr;
    memset(&ifr, 0, sizeof ifr);
    strncpy(ifr.ifr_name, argv[1], IFNAMSIZ - 1);
    if (sfd < 0 || ioctl(sfd, SIOCGIFINDEX, &ifr) < 0) {
        perror(argv[1]);
        return 1;
    }
    struct sockaddr_ll to = {.sll_family = AF_PACKET, .sll_ifindex = ifr.ifr_ifindex,
                             .sll_halen = ETH_ALEN};
    memcpy(to.sll_addr, dst, ETH_ALEN);
    if (ioctl(sfd, SIOCGIFHWADDR, &ifr) < 0) {
        perror("SIOCGIFHWADDR");
        return 1;
    }

    struct ethhdr *eh = (struct ethhdr *)frame;
    memcpy(eh->h_dest, dst, ETH_ALEN);
    memcpy(eh->h_source, ifr.ifr_hwaddr.sa_data, ETH_ALEN);
    eh->h_proto = htons(ETH_P_CUSTOM);
    memcpy(frame + ETH_HLEN, &iri, payload);
    size_t len = ETH_HLEN + payload;
    if (len < ETH_ZLEN) {                       /* pad to the Ethernet minimum */
        memset(frame + len, 0, ETH_ZLEN - len);
        len = ETH_ZLEN;
    }
    if (sendto(sfd, frame, len, 0, (struct sockaddr *)&to, sizeof to) != (ssize_t)len) {
        perror("sendto");
        return 1;
    }
    printf("sent a %zu-byte %s request\n", len, argv[3]);
    close(sfd);
    return 0;
}
