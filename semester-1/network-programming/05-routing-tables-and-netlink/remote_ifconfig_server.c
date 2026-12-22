/*
 * Applies configuration requests that arrive in Ethernet frames:
 *   remote_ifconfig_server IFACE [COUNT]
 *
 * Listens for frames of EtherType 0x8888 on IFACE carrying a struct ifrtinfo
 * (ifrtinfo.h) and applies each one with ioctl: an interface address
 * (SIOCSIFADDR, then SIOCSIFFLAGS to bring it up) or a route (SIOCADDRT).
 * Stops after COUNT requests (default: never). Needs CAP_NET_ADMIN.
 *
 * Every field comes from the network, so a frame that is too short, an
 * interface name without its terminating NUL or an address that is not IPv4
 * is ignored. Anyone on the link can still reconfigure this machine: there is
 * no authentication at all.
 */
#include <arpa/inet.h>
#include <linux/if_ether.h>
#include <linux/if_packet.h>
#include <net/if.h>
#include <net/route.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include "ifrtinfo.h"

static int configure_address(const struct ifrtinfo *iri)
{
    struct ifreq ifr;
    int sfd = socket(AF_INET, SOCK_DGRAM, 0);
    memset(&ifr, 0, sizeof ifr);
    strcpy(ifr.ifr_name, iri->iri_iname);           /* length checked by the caller */
    memcpy(&ifr.ifr_addr, &iri->iri_iaddr, sizeof iri->iri_iaddr);
    printf("address %s on %s\n", inet_ntoa(iri->iri_iaddr.sin_addr), iri->iri_iname);
    int rc = -1;
    if (sfd < 0 || ioctl(sfd, SIOCSIFADDR, &ifr) < 0)
        perror("SIOCSIFADDR");
    else if (ioctl(sfd, SIOCGIFFLAGS, &ifr) < 0)
        perror("SIOCGIFFLAGS");
    else if ((ifr.ifr_flags |= IFF_UP | IFF_RUNNING, ioctl(sfd, SIOCSIFFLAGS, &ifr)) < 0)
        perror("SIOCSIFFLAGS");
    else
        rc = 0;
    if (sfd >= 0)
        close(sfd);
    return rc;
}

static int configure_route(const struct ifrtinfo *iri)
{
    struct rtentry route;
    int sfd = socket(AF_INET, SOCK_DGRAM, 0);
    memset(&route, 0, sizeof route);
    memcpy(&route.rt_dst, &iri->iri_rtdst, sizeof iri->iri_rtdst);
    memcpy(&route.rt_genmask, &iri->iri_rtmsk, sizeof iri->iri_rtmsk);
    memcpy(&route.rt_gateway, &iri->iri_rtgip, sizeof iri->iri_rtgip);
    route.rt_flags = RTF_UP | RTF_GATEWAY;
    char dst[INET_ADDRSTRLEN], mask[INET_ADDRSTRLEN], gw[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &iri->iri_rtdst.sin_addr, dst, sizeof dst);
    inet_ntop(AF_INET, &iri->iri_rtmsk.sin_addr, mask, sizeof mask);
    inet_ntop(AF_INET, &iri->iri_rtgip.sin_addr, gw, sizeof gw);
    printf("route %s netmask %s via %s\n", dst, mask, gw);
    int rc = sfd >= 0 ? ioctl(sfd, SIOCADDRT, &route) : -1;
    if (rc < 0)
        perror("SIOCADDRT");
    if (sfd >= 0)
        close(sfd);
    return rc;
}

/* Returns a reason to ignore the request, or NULL if it is well formed. */
static const char *invalid(const struct ifrtinfo *iri)
{
    switch (iri->iri_type) {
    case IRI_T_ADDRESS:
        if (memchr(iri->iri_iname, '\0', IFNAMSIZ) == NULL)
            return "interface name without NUL";
        return iri->iri_iaddr.sin_family == AF_INET ? NULL : "address is not IPv4";
    case IRI_T_ROUTE:
        if (iri->iri_rtdst.sin_family != AF_INET || iri->iri_rtmsk.sin_family != AF_INET ||
            iri->iri_rtgip.sin_family != AF_INET)
            return "route address is not IPv4";
        return NULL;
    default:
        return "unknown request type";
    }
}

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s IFACE [COUNT]\n", argv[0]);
        return 2;
    }
    int count = argc == 3 ? atoi(argv[2]) : 0;
    int sfd = socket(AF_PACKET, SOCK_RAW, htons(ETH_P_CUSTOM));
    struct sockaddr_ll sll = {.sll_family = AF_PACKET, .sll_protocol = htons(ETH_P_CUSTOM),
                              .sll_ifindex = (int)if_nametoindex(argv[1])};
    if (sfd < 0 || sll.sll_ifindex == 0 || bind(sfd, (struct sockaddr *)&sll, sizeof sll) < 0) {
        perror(argv[1]);
        return 1;
    }
    printf("waiting for requests on %s\n", argv[1]);
    fflush(stdout);

    unsigned char frame[ETH_FRAME_LEN];
    for (int handled = 0; count == 0 || handled < count;) {
        struct sockaddr_ll from;
        socklen_t fromlen = sizeof from;
        ssize_t n = recvfrom(sfd, frame, sizeof frame, 0, (struct sockaddr *)&from, &fromlen);
        if (n < 0) {
            perror("recvfrom");
            return 1;
        }
        if (from.sll_pkttype == PACKET_OUTGOING)
            continue;
        handled++;
        if ((size_t)n < ETH_HLEN + sizeof(struct ifrtinfo)) {
            printf("ignored: %zd-byte frame is too short for a request\n", n);
        } else {
            struct ifrtinfo iri;                     /* copied: the payload may be unaligned */
            memcpy(&iri, frame + ETH_HLEN, sizeof iri);
            const char *why = invalid(&iri);
            if (why != NULL)
                printf("ignored: %s\n", why);
            else if (iri.iri_type == IRI_T_ADDRESS)
                configure_address(&iri);
            else
                configure_route(&iri);
        }
        fflush(stdout);
    }
    close(sfd);
    return 0;
}
