/*
 * Turns promiscuous mode on or off: if_promisc IFACE 0|1
 *
 * Reads the interface flags with SIOCGIFFLAGS, changes IFF_PROMISC and writes
 * them back with SIOCSIFFLAGS. Needs CAP_NET_ADMIN.
 */
#include <linux/if.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

/* Accepts exactly "0" or "1"; strtol alone would also accept "1x" or "". */
static int parse_switch(const char *s)
{
    char *end;
    long v = strtol(s, &end, 10);
    return (end != s && *end == '\0' && (v == 0 || v == 1)) ? (int)v : -1;
}

int main(int argc, char **argv)
{
    int on = argc == 3 ? parse_switch(argv[2]) : -1;
    if (on < 0) {
        fprintf(stderr, "usage: %s IFACE 0|1   (0: promiscuous mode off, 1: on)\n", argv[0]);
        return 2;
    }
    int sfd = socket(AF_INET, SOCK_DGRAM, 0);
    if (sfd < 0) {
        perror("socket");
        return 1;
    }
    struct ifreq ifr;
    memset(&ifr, 0, sizeof ifr);
    strncpy(ifr.ifr_name, argv[1], IFNAMSIZ - 1);
    if (ioctl(sfd, SIOCGIFFLAGS, &ifr) < 0) {
        perror("SIOCGIFFLAGS");
        return 1;
    }
    if (on)
        ifr.ifr_flags |= IFF_PROMISC;
    else
        ifr.ifr_flags &= ~IFF_PROMISC;
    if (ioctl(sfd, SIOCSIFFLAGS, &ifr) < 0) {
        perror("SIOCSIFFLAGS");
        return 1;
    }
    printf("%s: promiscuous mode %s\n", argv[1], on ? "on" : "off");
    close(sfd);
    return 0;
}
