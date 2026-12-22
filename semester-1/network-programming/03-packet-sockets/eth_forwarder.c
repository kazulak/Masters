/*
 * Forwards frames of EtherType 0x8888: eth_forwarder IN_IFACE OUT_IFACE DST_MAC [COUNT]
 *
 * Receives each frame on IN_IFACE, rewrites its destination to DST_MAC and its
 * source to OUT_IFACE's MAC address, and sends it on OUT_IFACE. Stops after
 * COUNT frames (default: never). IN_IFACE and OUT_IFACE may be the same: a
 * socket bound to one EtherType sees only arriving frames, so the forwarder
 * does not receive, and forward again, the frames it sends itself. Needs
 * CAP_NET_RAW.
 */
#include "eth.h"

int main(int argc, char **argv)
{
    unsigned char dst[ETH_ALEN], src[ETH_ALEN], frame[ETH_FRAME_LEN];
    if (argc < 4 || argc > 5 || parse_mac(argv[3], dst) < 0) {
        fprintf(stderr, "usage: %s IN_IFACE OUT_IFACE DST_MAC [COUNT]\n", argv[0]);
        return 2;
    }
    int count = argc == 5 ? atoi(argv[4]) : 0, out_index;
    int in = open_bound(argv[1], ETH_P_CUSTOM, NULL);
    int out = open_bound(argv[2], ETH_P_CUSTOM, &out_index);
    own_mac(argv[2], src);

    struct sockaddr_ll to = {.sll_family = AF_PACKET, .sll_ifindex = out_index,
                             .sll_halen = ETH_ALEN};
    memcpy(to.sll_addr, dst, ETH_ALEN);
    char from_text[18], to_text[18];
    printf("forwarding 0x%04x frames from %s to %s on %s\n", ETH_P_CUSTOM, argv[1],
           mac_text(dst, to_text), argv[2]);
    fflush(stdout);

    for (int forwarded = 0; count == 0 || forwarded < count;) {
        struct sockaddr_ll from;
        socklen_t fromlen = sizeof from;
        ssize_t len = recvfrom(in, frame, sizeof frame, 0, (struct sockaddr *)&from, &fromlen);
        if (len < 0) {
            perror("recvfrom");
            return 1;
        }
        if (len < ETH_HLEN)
            continue;
        struct ethhdr *eh = (struct ethhdr *)frame;
        mac_text(eh->h_source, from_text);
        memcpy(eh->h_dest, dst, ETH_ALEN);
        memcpy(eh->h_source, src, ETH_ALEN);
        if (sendto(out, frame, (size_t)len, 0, (struct sockaddr *)&to, sizeof to) != len) {
            perror("sendto");
            return 1;
        }
        printf("forwarded %zd bytes from %s to %s\n", len, from_text, to_text);
        fflush(stdout);
        forwarded++;
    }
    return 0;
}
