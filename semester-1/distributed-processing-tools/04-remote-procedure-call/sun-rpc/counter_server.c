/* Server procedures for counter.x. The dispatcher and main() come from rpcgen
 * (counter_svc.c); it registers the program with rpcbind for UDP and TCP.
 *
 * Neither operation is idempotent: if the client retransmits a request whose
 * reply was lost, the server runs it again. ../README.md shows this happening.
 */
#include <stdio.h>
#include "counter.h"

static int counter = 0;

int *increment_1_svc(int *amount, struct svc_req *req)
{
    (void)req;
    static int result;
    counter += *amount;
    result = counter;
    fprintf(stderr, "increment %d -> %d\n", *amount, result);
    return &result;
}

int *decrement_1_svc(int *amount, struct svc_req *req)
{
    (void)req;
    static int result;
    counter -= *amount;
    result = counter;
    fprintf(stderr, "decrement %d -> %d\n", *amount, result);
    return &result;
}

int *value_1_svc(void *arg, struct svc_req *req)
{
    (void)arg;
    (void)req;
    static int result;
    result = counter;
    return &result;
}
