/*
 * The ledger client.
 *
 *   client PORT udp|tcp CALLS RETRIES   make CALLS calls of ADD(1)
 *   client PORT stats                   print the server's counters
 *
 * Over UDP the RPC library retransmits a call with the same xid every 50 ms
 * until a reply arrives or 500 ms pass. Over TCP it does not retransmit: if the
 * connection breaks, the call fails. A failed call is retried by this program up
 * to RETRIES times with the same seq; over TCP each retry opens a new
 * connection. Prints "done D failed F attempts A".
 */
#include <arpa/inet.h>
#include <rpc/rpc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ledger.h"

static struct sockaddr_in server;
static const struct timeval TOTAL = {0, 500000}, RETRANSMIT = {0, 50000};

/* xdr_void is declared without parameters, so it cannot be cast to xdrproc_t cleanly. */
static bool_t xdr_nothing(XDR *xdrs, void *p)
{
    (void)xdrs;
    (void)p;
    return TRUE;
}

static CLIENT *connect_to(int udp)
{
    int sock = RPC_ANYSOCK;
    CLIENT *c = udp ? clntudp_create(&server, LEDGER, LEDGER_V1, RETRANSMIT, &sock)
                    : clnttcp_create(&server, LEDGER, LEDGER_V1, &sock, 0, 0);
    if (c != NULL)
        clnt_control(c, CLSET_TIMEOUT, (char *)&TOTAL);
    return c;
}

int main(int argc, char **argv)
{
    if (argc < 3 || (strcmp(argv[2], "stats") != 0 && argc < 5)) {
        fprintf(stderr, "usage: %s PORT udp|tcp CALLS RETRIES\n       %s PORT stats\n",
                argv[0], argv[0]);
        return 2;
    }
    server = (struct sockaddr_in){.sin_family = AF_INET, .sin_port = htons(atoi(argv[1])),
                                  .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};

    if (strcmp(argv[2], "stats") == 0) {
        CLIENT *c = connect_to(0);
        struct stats st;
        memset(&st, 0, sizeof st);
        if (c == NULL || clnt_call(c, STATS, (xdrproc_t)xdr_nothing, NULL,
                                   (xdrproc_t)xdr_stats, (char *)&st, TOTAL) != RPC_SUCCESS) {
            fprintf(stderr, "stats: no answer\n");
            return 1;
        }
        printf("value %d executed %d replayed %d distinct %d repeated %d\n",
               st.value, st.executed, st.replayed, st.distinct, st.repeated);
        clnt_destroy(c);
        return 0;
    }

    int udp = strcmp(argv[2], "udp") == 0;
    int calls = atoi(argv[3]), retries = atoi(argv[4]);
    int done = 0, failed = 0, attempts = 0;
    add_args args = {.client = (unsigned)getpid(), .amount = 1};
    CLIENT *c = NULL;

    for (int i = 1; i <= calls; i++) {
        args.seq = (unsigned)i;
        for (int attempt = 0;; attempt++) {
            if (c == NULL && (c = connect_to(udp)) == NULL) {
                clnt_pcreateerror("connect");
                return 1;
            }
            int result;
            attempts++;
            if (clnt_call(c, ADD, (xdrproc_t)xdr_add_args, (char *)&args,
                          (xdrproc_t)xdr_int, (char *)&result, TOTAL) == RPC_SUCCESS) {
                done++;
                break;
            }
            if (!udp) {                       /* the connection is gone */
                clnt_destroy(c);
                c = NULL;
            }
            if (attempt == retries) {
                failed++;
                break;
            }
        }
    }
    if (c != NULL)
        clnt_destroy(c);
    printf("done %d failed %d attempts %d\n", done, failed, attempts);
    return 0;
}
