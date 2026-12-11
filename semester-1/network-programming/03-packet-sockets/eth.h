/* Helpers shared by the packet-socket programs in this topic. */
#ifndef ETH_H
#define ETH_H

#include <arpa/inet.h>
#include <ctype.h>
#include <linux/if_ether.h>
#include <linux/if_packet.h>
#include <net/if.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

/* An EtherType from the range for local experiments. */
#define ETH_P_CUSTOM 0x8888

/* A packet socket that receives frames of EtherType proto (ETH_P_ALL: all) on iface only. */
static inline int open_bound(const char *iface, int proto, int *ifindex)
{
    int fd = socket(AF_PACKET, SOCK_RAW, htons(proto));
    if (fd < 0) {
        perror("socket(AF_PACKET)");
        exit(1);
    }
    int index = (int)if_nametoindex(iface);
    if (index == 0) {
        perror(iface);
        exit(1);
    }
    struct sockaddr_ll sll = {.sll_family = AF_PACKET, .sll_protocol = htons(proto),
                              .sll_ifindex = index};
    if (bind(fd, (struct sockaddr *)&sll, sizeof sll) < 0) {
        perror("bind");
        exit(1);
    }
    if (ifindex != NULL)
        *ifindex = index;
    return fd;
}

static inline int parse_mac(const char *s, unsigned char mac[ETH_ALEN])
{
    char extra;
    return sscanf(s, "%hhx:%hhx:%hhx:%hhx:%hhx:%hhx%c", &mac[0], &mac[1], &mac[2], &mac[3],
                  &mac[4], &mac[5], &extra) == 6 ? 0 : -1;
}

static inline const char *mac_text(const unsigned char mac[ETH_ALEN], char out[18])
{
    snprintf(out, 18, "%02x:%02x:%02x:%02x:%02x:%02x", mac[0], mac[1], mac[2], mac[3], mac[4],
             mac[5]);
    return out;
}

static inline void own_mac(const char *iface, unsigned char mac[ETH_ALEN])
{
    struct ifreq ifr;
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    memset(&ifr, 0, sizeof ifr);
    strncpy(ifr.ifr_name, iface, IFNAMSIZ - 1);
    if (fd < 0 || ioctl(fd, SIOCGIFHWADDR, &ifr) < 0) {
        perror("SIOCGIFHWADDR");
        exit(1);
    }
    memcpy(mac, ifr.ifr_hwaddr.sa_data, ETH_ALEN);
    close(fd);
}

/*
 * Prints at most len bytes as text, up to the first NUL (padding); other
 * unprintable bytes as '.'. The data is not NUL-terminated: printing it with
 * %s would read past the frame.
 */
static inline void print_text(const unsigned char *data, size_t len)
{
    for (size_t i = 0; i < len && data[i] != '\0'; i++)
        putchar(isprint(data[i]) ? data[i] : '.');
}

#endif
