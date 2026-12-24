/*
 * Real threads, real preemption: THREADS threads share a stack of NODES nodes and each
 * repeatedly pops a node (freeing it to its own pool) and pushes a value (reusing that node).
 * Few nodes and many reuses make ABA likely, but nothing forces it, so the naive count is
 * reported, not asserted. After each round the stack must again hold exactly NODES nodes and
 * no cycle; the program fails only if the tagged stack is ever corrupted.
 *
 * Usage: ./stress [rounds] [iterations per thread]
 */
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>

#include "stack.h"

#define THREADS 4
#define NODES 4

static struct stack s;
static long iterations;

static void *worker(void *arg)
{
    struct pool p = {NIL};
    int v;
    for (long k = 0; k < iterations; k++) {
        if (pop(&s, &p, &v))
            push(&s, &p, v);
        /* An occasional yield in the middle of nothing: lets the scheduler interleave the
         * threads finely even when there are more cores than threads. */
        if ((k + (long)(intptr_t)arg) % 64 == 0)
            sched_yield();
    }
    return NULL;
}

/* Returns true if the stack is intact after a round. */
static bool run_round(bool tagged)
{
    struct pool init;
    pthread_t t[THREADS];
    int out[MAX_NODES];

    stack_init(&s, tagged);
    pool_init(&s, &init, 0, NODES);
    for (int i = 0; i < NODES; i++)
        push(&s, &init, i);
    for (intptr_t i = 0; i < THREADS; i++)
        pthread_create(&t[i], NULL, worker, (void *)i);
    for (int i = 0; i < THREADS; i++)
        pthread_join(t[i], NULL);
    /* Every pop is followed by a push of the same node, so a quiescent stack holds all NODES
     * nodes. A cycle (-1) or a smaller count means nodes were lost or linked twice. */
    return walk(&s, out, MAX_NODES) == NODES;
}

int main(int argc, char **argv)
{
    int rounds = argc > 1 ? atoi(argv[1]) : 20;
    iterations = argc > 2 ? atol(argv[2]) : 200000;
    int corrupted[2] = {0, 0};

    for (int tagged = 0; tagged <= 1; tagged++) {
        for (int r = 0; r < rounds; r++)
            corrupted[tagged] += !run_round(tagged);
        printf("%-6s stack: %d of %d rounds corrupted (%d threads, %d nodes, %ld pops each)\n",
               tagged ? "tagged" : "naive", corrupted[tagged], rounds, THREADS, NODES,
               iterations);
    }
    return corrupted[1] == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
