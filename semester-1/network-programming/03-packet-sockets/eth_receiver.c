/*
 * Prints the frames of EtherType 0x8888 that arrive on an interface:
 *   eth_receiver IFACE [COUNT]
 *
 * Stops after COUNT frames (default: never). A socket bound to one EtherType
 * sees only frames arriving on the interface, not those this host sends (only
 * an ETH_P_ALL socket sees those, see eth_filter_receiver.c). Needs CAP_NET_RAW.
 */
#include "eth.h"

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s IFACE [COUNT]\n", argv[0]);
        return 2;
    }
    int count = argc == 3 ? atoi(argv[2]) : 0;
    int fd = open_bound(argv[1], ETH_P_CUSTOM, NULL);
    printf("listening for EtherType 0x%04x on %s\n", ETH_P_CUSTOM, argv[1]);
    fflush(stdout);

    unsigned char frame[ETH_FRAME_LEN];
    char src[18], dst[18];
    for (int received = 0; count == 0 || received < count;) {
        struct sockaddr_ll from;
        socklen_t fromlen = sizeof from;
        ssize_t len = recvfrom(fd, frame, sizeof frame, 0, (struct sockaddr *)&from, &fromlen);
        if (len < 0) {
            perror("recvfrom");
            return 1;
        }
        if (len < ETH_HLEN)
            continue;
        const struct ethhdr *eh = (const struct ethhdr *)frame;
        printf("%zd bytes from %s to %s: ", len, mac_text(eh->h_source, src),
               mac_text(eh->h_dest, dst));
        print_text(frame + ETH_HLEN, (size_t)len - ETH_HLEN);
        printf("\n");
        fflush(stdout);
        received++;
    }
    close(fd);
    return 0;
}
