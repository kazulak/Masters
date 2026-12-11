/*
 * Lists every interface address with getifaddrs(3): ifaddrs
 *
 * getifaddrs returns one entry per address: IPv4 (with netmask and broadcast),
 * IPv6, and AF_PACKET for the link layer (the MAC address). Unlike
 * SIOCGIFCONF (ifinfo.c) it also reports IPv6 addresses and interfaces with no
 * IPv4 address.
 */
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netpacket/packet.h>
#include <stdio.h>
#include <sys/socket.h>

static const char *addr_text(const struct sockaddr *sa, char *buf, socklen_t len)
{
    const void *a = sa->sa_family == AF_INET ? (const void *)&((const struct sockaddr_in *)sa)->sin_addr
                                             : (const void *)&((const struct sockaddr_in6 *)sa)->sin6_addr;
    return inet_ntop(sa->sa_family, a, buf, len);
}

static void print_entry(const struct ifaddrs *ifa)
{
    static const struct { unsigned flag; const char *name; } flags[] = {
        {IFF_UP, "UP"}, {IFF_BROADCAST, "BROADCAST"}, {IFF_LOOPBACK, "LOOPBACK"},
        {IFF_POINTOPOINT, "POINTOPOINT"}, {IFF_RUNNING, "RUNNING"}, {IFF_NOARP, "NOARP"},
        {IFF_PROMISC, "PROMISC"}, {IFF_MULTICAST, "MULTICAST"},
    };
    char buf[INET6_ADDRSTRLEN];

    printf("Interface: %s\n  Flags:", ifa->ifa_name);
    for (size_t i = 0; i < sizeof flags / sizeof flags[0]; i++)
        if (ifa->ifa_flags & flags[i].flag)
            printf(" %s", flags[i].name);
    printf("\n");
    if (ifa->ifa_addr == NULL)
        return;

    switch (ifa->ifa_addr->sa_family) {
    case AF_INET:
        printf("  IPv4 Address: %s\n", addr_text(ifa->ifa_addr, buf, sizeof buf));
        if (ifa->ifa_netmask != NULL)
            printf("  Netmask: %s\n", addr_text(ifa->ifa_netmask, buf, sizeof buf));
        if ((ifa->ifa_flags & IFF_BROADCAST) && ifa->ifa_broadaddr != NULL)
            printf("  Broadcast: %s\n", addr_text(ifa->ifa_broadaddr, buf, sizeof buf));
        break;
    case AF_INET6:
        printf("  IPv6 Address: %s\n", addr_text(ifa->ifa_addr, buf, sizeof buf));
        break;
    case AF_PACKET: {
        const struct sockaddr_ll *ll = (const struct sockaddr_ll *)ifa->ifa_addr;
        if (ll->sll_halen == 6)
            printf("  MAC Address: %02x:%02x:%02x:%02x:%02x:%02x\n", ll->sll_addr[0],
                   ll->sll_addr[1], ll->sll_addr[2], ll->sll_addr[3], ll->sll_addr[4],
                   ll->sll_addr[5]);
        break;
    }
    default:
        printf("  Address family: %d\n", ifa->ifa_addr->sa_family);
    }
}

int main(void)
{
    struct ifaddrs *list;
    if (getifaddrs(&list) == -1) {
        perror("getifaddrs");
        return 1;
    }
    for (struct ifaddrs *ifa = list; ifa != NULL; ifa = ifa->ifa_next)
        print_entry(ifa);
    freeifaddrs(list);
    return 0;
}
