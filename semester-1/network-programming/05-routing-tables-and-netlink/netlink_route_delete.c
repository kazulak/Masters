/*
 * Deletes an IPv4 route through rtnetlink:
 *   netlink_route_delete DST PREFIX_LEN GATEWAY IFACE
 *
 * Sends one RTM_DELROUTE request and reads the kernel's acknowledgement. A
 * delete request describes the route to remove, and a field left unspecified
 * matches any value:
 *   - protocol 0 (RTPROT_UNSPEC) matches routes added by anyone. `ip route add`
 *     and SIOCADDRT mark their routes "boot", routing daemons use their own
 *     numbers; asking for RTPROT_STATIC would match none of those.
 *   - scope RT_SCOPE_NOWHERE matches any scope.
 * This is what `ip route del` sends. Needs CAP_NET_ADMIN.
 */
#include <arpa/inet.h>
#include <errno.h>
#include <linux/rtnetlink.h>
#include <net/if.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

struct route_request {
    struct nlmsghdr nlh;
    struct rtmsg rtm;
    char attrs[256];
};

/* Appends a route attribute after the message's current end. */
static void add_rtattr(struct route_request *req, int type, const void *data, size_t len)
{
    struct rtattr *rta = (struct rtattr *)((char *)req + NLMSG_ALIGN(req->nlh.nlmsg_len));
    rta->rta_type = (unsigned short)type;
    rta->rta_len = (unsigned short)RTA_LENGTH(len);
    memcpy(RTA_DATA(rta), data, len);
    req->nlh.nlmsg_len = NLMSG_ALIGN(req->nlh.nlmsg_len) + RTA_ALIGN(rta->rta_len);
}

int main(int argc, char **argv)
{
    struct in_addr dst, gw;
    char *end;
    long prefix = argc == 5 ? strtol(argv[2], &end, 10) : -1;
    if (argc != 5 || *end != '\0' || prefix < 0 || prefix > 32 ||
        inet_pton(AF_INET, argv[1], &dst) != 1 || inet_pton(AF_INET, argv[3], &gw) != 1) {
        fprintf(stderr, "usage: %s DST PREFIX_LEN GATEWAY IFACE\n", argv[0]);
        fprintf(stderr, "example: %s 192.168.50.0 24 10.0.2.2 eth0\n", argv[0]);
        return 2;
    }
    int ifindex = (int)if_nametoindex(argv[4]);
    if (ifindex == 0) {
        perror(argv[4]);
        return 1;
    }

    struct route_request req;
    memset(&req, 0, sizeof req);
    req.nlh.nlmsg_len = NLMSG_LENGTH(sizeof(struct rtmsg));
    req.nlh.nlmsg_type = RTM_DELROUTE;
    req.nlh.nlmsg_flags = NLM_F_REQUEST | NLM_F_ACK;
    req.nlh.nlmsg_seq = 1;
    req.rtm.rtm_family = AF_INET;
    req.rtm.rtm_dst_len = (unsigned char)prefix;
    req.rtm.rtm_table = RT_TABLE_MAIN;
    req.rtm.rtm_protocol = RTPROT_UNSPEC;
    req.rtm.rtm_scope = RT_SCOPE_NOWHERE;
    req.rtm.rtm_type = RTN_UNSPEC;
    add_rtattr(&req, RTA_DST, &dst, sizeof dst);
    add_rtattr(&req, RTA_GATEWAY, &gw, sizeof gw);
    add_rtattr(&req, RTA_OIF, &ifindex, sizeof ifindex);

    int sfd = socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE);
    struct sockaddr_nl kernel = {.nl_family = AF_NETLINK};
    if (sfd < 0 || sendto(sfd, &req, req.nlh.nlmsg_len, 0, (struct sockaddr *)&kernel,
                          sizeof kernel) < 0) {
        perror("netlink");
        return 1;
    }

    /* The acknowledgement is an NLMSG_ERROR message: error 0 means success. */
    char buf[4096];
    ssize_t len = recv(sfd, buf, sizeof buf, 0);
    if (len < 0) {
        perror("recv");
        return 1;
    }
    for (struct nlmsghdr *h = (struct nlmsghdr *)buf; NLMSG_OK(h, (size_t)len);
         h = NLMSG_NEXT(h, len)) {
        if (h->nlmsg_seq != req.nlh.nlmsg_seq || h->nlmsg_type != NLMSG_ERROR)
            continue;
        if (h->nlmsg_len < NLMSG_LENGTH(sizeof(struct nlmsgerr))) {
            fprintf(stderr, "truncated acknowledgement\n");
            return 1;
        }
        int err = ((struct nlmsgerr *)NLMSG_DATA(h))->error;
        if (err != 0) {
            fprintf(stderr, "cannot delete %s/%ld via %s: %s\n", argv[1], prefix, argv[3],
                    strerror(-err));
            return 1;
        }
        printf("deleted %s/%ld via %s dev %s\n", argv[1], prefix, argv[3], argv[4]);
        close(sfd);
        return 0;
    }
    fprintf(stderr, "no acknowledgement from the kernel\n");
    return 1;
}
