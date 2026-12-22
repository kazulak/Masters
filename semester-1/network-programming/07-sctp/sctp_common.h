/* Socket options shared by the SCTP server and client in this topic. */
#ifndef SCTP_COMMON_H
#define SCTP_COMMON_H

#include <netinet/in.h>
#include <netinet/sctp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

#define STREAMS 2

static inline void must(int rc, const char *what)
{
    if (rc < 0) {
        perror(what);
        exit(1);
    }
}

/*
 * Two streams in each direction; a heartbeat every 2 s and at most 2 s between
 * retransmissions, so that a dead peer is noticed within seconds; the stream
 * number of every received message (SCTP_RECVRCVINFO); and notifications when
 * an association comes up or goes down (SCTP_EVENT).
 */
static inline void configure(int fd)
{
    struct sctp_initmsg init = {.sinit_num_ostreams = STREAMS, .sinit_max_instreams = STREAMS};
    must(setsockopt(fd, IPPROTO_SCTP, SCTP_INITMSG, &init, sizeof init), "SCTP_INITMSG");

    struct sctp_paddrparams hb;
    memset(&hb, 0, sizeof hb);
    hb.spp_flags = SPP_HB_ENABLE;
    hb.spp_hbinterval = 2000;
    must(setsockopt(fd, IPPROTO_SCTP, SCTP_PEER_ADDR_PARAMS, &hb, sizeof hb), "SCTP_PEER_ADDR_PARAMS");

    struct sctp_rtoinfo rto = {.srto_max = 2000};
    must(setsockopt(fd, IPPROTO_SCTP, SCTP_RTOINFO, &rto, sizeof rto), "SCTP_RTOINFO");

    int on = 1;
    must(setsockopt(fd, IPPROTO_SCTP, SCTP_RECVRCVINFO, &on, sizeof on), "SCTP_RECVRCVINFO");

    struct sctp_event ev = {.se_type = SCTP_ASSOC_CHANGE, .se_on = 1};
    must(setsockopt(fd, IPPROTO_SCTP, SCTP_EVENT, &ev, sizeof ev), "SCTP_EVENT");
}

/* Describes an association-change notification. */
static inline const char *assoc_state(const union sctp_notification *n)
{
    switch (n->sn_assoc_change.sac_state) {
    case SCTP_COMM_UP: return "up";
    case SCTP_COMM_LOST: return "lost";
    case SCTP_RESTART: return "restarted";
    case SCTP_SHUTDOWN_COMP: return "shut down";
    case SCTP_CANT_STR_ASSOC: return "could not start";
    default: return "changed";
    }
}

#endif
