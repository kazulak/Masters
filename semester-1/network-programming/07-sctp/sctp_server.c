/*
 * A one-to-many SCTP echo server: sctp_server [PORT] [COUNT]
 *
 * One SOCK_SEQPACKET socket serves every association; there is no accept().
 * Each message is echoed back on the stream it arrived on. Notifications of
 * associations coming up and going down arrive on the same socket, marked with
 * MSG_NOTIFICATION. Listens on PORT (default 5070) and stops after COUNT
 * messages (default: never).
 */
#include <arpa/inet.h>
#include <unistd.h>

#include "sctp_common.h"

int main(int argc, char **argv)
{
    int port = argc > 1 ? atoi(argv[1]) : 5070, count = argc > 2 ? atoi(argv[2]) : 0, on = 1;
    int fd = socket(AF_INET, SOCK_SEQPACKET, IPPROTO_SCTP);
    must(fd, "socket(SCTP)");
    must(setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on), "SO_REUSEADDR");
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons(port),
                               .sin_addr.s_addr = htonl(INADDR_ANY)};
    must(bind(fd, (struct sockaddr *)&addr, sizeof addr), "bind");
    configure(fd);
    must(listen(fd, 16), "listen");
    printf("listening on SCTP port %d with %d streams\n", port, STREAMS);
    fflush(stdout);

    char buf[2048];
    for (int messages = 0; count == 0 || messages < count;) {
        struct iovec iov = {.iov_base = buf, .iov_len = sizeof buf};
        struct sockaddr_in from;
        socklen_t fromlen = sizeof from;
        struct sctp_rcvinfo info;
        socklen_t infolen = sizeof info;
        unsigned int infotype = 0;
        int flags = 0;
        ssize_t n = sctp_recvv(fd, &iov, 1, (struct sockaddr *)&from, &fromlen, &info, &infolen,
                               &infotype, &flags);
        if (n < 0) {
            perror("sctp_recvv");
            return 1;
        }
        if (flags & MSG_NOTIFICATION) {
            const union sctp_notification *note = (const union sctp_notification *)buf;
            if (note->sn_header.sn_type == SCTP_ASSOC_CHANGE)
                printf("association %d with %s: %s\n", note->sn_assoc_change.sac_assoc_id,
                       inet_ntoa(from.sin_addr), assoc_state(note));
            fflush(stdout);
            continue;
        }
        if (infotype != SCTP_RECVV_RCVINFO) {
            fprintf(stderr, "no stream information with the message\n");
            return 1;
        }
        printf("stream %u from %s: %.*s\n", info.rcv_sid, inet_ntoa(from.sin_addr), (int)n, buf);
        fflush(stdout);

        struct sctp_sndinfo reply = {.snd_sid = info.rcv_sid, .snd_assoc_id = info.rcv_assoc_id};
        iov.iov_len = (size_t)n;
        if (sctp_sendv(fd, &iov, 1, NULL, 0, &reply, sizeof reply, SCTP_SENDV_SNDINFO, 0) < 0)
            perror("sctp_sendv");
        messages++;
    }
    close(fd);
    return 0;
}
