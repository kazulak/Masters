/*
 * Sends Ethernet frames of EtherType 0x8888: eth_sender IFACE DST_MAC MESSAGE [COUNT]
 *
 * Builds the whole frame (destination, source, EtherType, payload) and sends it
 * through a packet socket, COUNT times (default 1). A frame shorter than the
 * Ethernet minimum of 60 bytes (64 with the checksum the card adds) is padded
 * with zeros here, as a network card would. Needs CAP_NET_RAW.
 */
#include "eth.h"

int main(int argc, char **argv)
{
    unsigned char dst[ETH_ALEN], src[ETH_ALEN], frame[ETH_FRAME_LEN];
    if (argc < 4 || argc > 5 || parse_mac(argv[2], dst) < 0) {
        fprintf(stderr, "usage: %s IFACE DST_MAC MESSAGE [COUNT]\n", argv[0]);
        return 2;
    }
    size_t msg_len = strlen(argv[3]);
    if (msg_len > ETH_DATA_LEN) {
        fprintf(stderr, "message longer than %d bytes\n", ETH_DATA_LEN);
        return 2;
    }
    int count = argc == 5 ? atoi(argv[4]) : 1, ifindex;
    int fd = open_bound(argv[1], ETH_P_CUSTOM, &ifindex);
    own_mac(argv[1], src);

    struct ethhdr *eh = (struct ethhdr *)frame;
    memcpy(eh->h_dest, dst, ETH_ALEN);
    memcpy(eh->h_source, src, ETH_ALEN);
    eh->h_proto = htons(ETH_P_CUSTOM);
    memset(frame + ETH_HLEN, 0, ETH_ZLEN - ETH_HLEN);
    memcpy(frame + ETH_HLEN, argv[3], msg_len);
    size_t len = ETH_HLEN + msg_len < ETH_ZLEN ? ETH_ZLEN : ETH_HLEN + msg_len;

    struct sockaddr_ll to = {.sll_family = AF_PACKET, .sll_ifindex = ifindex,
                             .sll_halen = ETH_ALEN};
    memcpy(to.sll_addr, dst, ETH_ALEN);
    char text[18];
    for (int i = 0; i < count; i++) {
        if (sendto(fd, frame, len, 0, (struct sockaddr *)&to, sizeof to) != (ssize_t)len) {
            perror("sendto");
            return 1;
        }
        printf("sent %zu bytes to %s\n", len, mac_text(dst, text));
    }
    close(fd);
    return 0;
}
