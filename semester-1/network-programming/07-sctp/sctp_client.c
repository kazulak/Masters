/*
 * A one-to-one SCTP client: sctp_client HOST [PORT] [COUNT]
 *
 * Connects a SOCK_STREAM SCTP socket to HOST (IPv4) and sends COUNT messages
 * (default 4), alternating between streams 0 and 1, printing the stream each
 * echo comes back on. PORT defaults to 5070.
 */
#include <arpa/inet.h>
#include <unistd.h>

#include "sctp_common.h"

int main(int argc, char **argv)
{
    struct sockaddr_in server = {.sin_family = AF_INET};
    if (argc < 2 || inet_pton(AF_INET, argv[1], &server.sin_addr) != 1) {
        fprintf(stderr, "usage: %s HOST [PORT] [COUNT]\n", argv[0]);
        return 2;
    }
    server.sin_port = htons(argc > 2 ? atoi(argv[2]) : 5070);
    int count = argc > 3 ? atoi(argv[3]) : 4;

    int fd = socket(AF_INET, SOCK_STREAM, IPPROTO_SCTP);
    must(fd, "socket(SCTP)");
    configure(fd);
    must(connect(fd, (struct sockaddr *)&server, sizeof server), "connect");
    printf("connected to %s\n", argv[1]);

    char msg[64], buf[2048];
    for (int i = 1; i <= count;) {
        int len = snprintf(msg, sizeof msg, "message %d", i);
        struct iovec iov = {.iov_base = msg, .iov_len = (size_t)len};
        struct sctp_sndinfo snd = {.snd_sid = (uint16_t)((i - 1) % STREAMS)};
        if (sctp_sendv(fd, &iov, 1, NULL, 0, &snd, sizeof snd, SCTP_SENDV_SNDINFO, 0) < 0) {
            perror("sctp_sendv");
            return 1;
        }

        struct sctp_rcvinfo info;
        socklen_t infolen = sizeof info;
        unsigned int infotype = 0;
        int flags = 0;
        iov = (struct iovec){.iov_base = buf, .iov_len = sizeof buf};
        ssize_t n;
        do {                                    /* skip notifications such as "up" */
            flags = 0;
            n = sctp_recvv(fd, &iov, 1, NULL, NULL, &info, &infolen, &infotype, &flags);
        } while (n > 0 && (flags & MSG_NOTIFICATION));
        if (n <= 0) {
            perror(n < 0 ? "sctp_recvv" : "the server closed the association");
            return 1;
        }
        printf("sent on stream %u, echo on stream %u: %.*s\n", snd.snd_sid,
               infotype == SCTP_RECVV_RCVINFO ? info.rcv_sid : 0xffff, (int)n, buf);
        i++;
    }
    close(fd);
    return 0;
}
