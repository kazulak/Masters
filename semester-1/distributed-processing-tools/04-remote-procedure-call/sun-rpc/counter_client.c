/* Calls the remote counter.
 *
 *   counter_client HOST increment N [udp|tcp]
 *   counter_client HOST decrement N [udp|tcp]
 *   counter_client HOST value [udp|tcp]
 *
 * Prints the counter value the server returned.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "counter.h"

static void usage(const char *prog)
{
    fprintf(stderr, "usage: %s HOST increment|decrement N [udp|tcp]\n"
                    "       %s HOST value [udp|tcp]\n", prog, prog);
    exit(2);
}

int main(int argc, char *argv[])
{
    if (argc < 3) usage(argv[0]);
    const char *host = argv[1], *op = argv[2];
    int takes_amount = strcmp(op, "value") != 0;
    if (takes_amount && argc < 4) usage(argv[0]);
    const char *proto = argc > 3 + takes_amount ? argv[3 + takes_amount] : "udp";

    CLIENT *clnt = clnt_create(host, COUNTER, V1, proto);
    if (clnt == NULL) {
        clnt_pcreateerror(host);
        return 1;
    }

    int *result;
    int amount = takes_amount ? atoi(argv[3]) : 0;
    if (strcmp(op, "increment") == 0)
        result = increment_1(&amount, clnt);
    else if (strcmp(op, "decrement") == 0)
        result = decrement_1(&amount, clnt);
    else if (strcmp(op, "value") == 0)
        result = value_1(NULL, clnt);
    else
        usage(argv[0]);

    if (result == NULL) {
        clnt_perror(clnt, "call failed");
        clnt_destroy(clnt);
        return 1;
    }
    printf("%d\n", *result);
    clnt_destroy(clnt);
    return 0;
}
