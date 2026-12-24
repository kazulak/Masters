/*
 * The classic A-B-A interleaving, played step by step on one OS thread so it happens every
 * time. "T1" and "T2" are two logical threads; the order of the calls is the schedule.
 *
 *   stack: A(1) -> B(2) -> C(3)
 *   T1: pop_begin           reads head = A, A.next = B, then is "preempted"
 *   T2: pop A, frees it     A goes back to the free list
 *   T2: pop B, keeps it     B is in use by T2, not in the stack
 *   T2: push(10)            the allocator hands out A again: A(10) -> C(3)
 *   T1: pop_commit          CAS(head, A, B): head is A again, so the naive CAS succeeds
 *   T2: frees B, push(20)   B is handed out again and linked onto head = B
 *
 * Naive: head = B and B.next = B, a cycle; C and every value in it are lost.
 * Tagged: the head word carries a tag that moved on, so T1's CAS fails and T1 retries.
 */
#include <stdio.h>
#include <stdlib.h>

#include "stack.h"

static int failures;

static void check(bool ok, const char *what)
{
    printf("  %-58s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok)
        failures++;
}

static void scenario(bool tagged)
{
    static struct stack s;
    struct pool p;
    int v, out[8];

    printf("%s stack:\n", tagged ? "tagged" : "naive");
    stack_init(&s, tagged);
    pool_init(&s, &p, 0, 3);
    push(&s, &p, 3);
    push(&s, &p, 2);
    push(&s, &p, 1);

    struct pop_attempt t1;
    pop_begin(&s, &t1);                     /* T1: head = A, next = B */
    uint32_t a = index_of(t1.head);

    pop(&s, &p, &v);                        /* T2: pops 1, frees A */
    uint32_t b = pop_node(&s);              /* T2: pops B and keeps it */
    push(&s, &p, 10);                       /* T2: A is reused for 10 */
    check(index_of(atomic_load(&s.head)) == a, "the allocator reused A, head is A again");

    bool committed = pop_commit(&s, &t1);   /* T1: CAS(head, A, B) */
    int t1_value = -1;
    if (committed) {
        t1_value = atomic_load(&s.nodes[a].value);
        pool_put(&s, &p, a);
    } else {
        pop(&s, &p, &t1_value);             /* T1 retries from the current head */
    }
    pool_put(&s, &p, b);                    /* T2: done with B, frees it */
    push(&s, &p, 20);                       /* T2: B is reused for 20 */
    int n = walk(&s, out, 8);

    if (!tagged) {
        check(committed, "T1's CAS succeeds although the stack changed (ABA)");
        check(n == -1, "the stack now contains a cycle B -> B, C is lost");
    } else {
        check(!committed, "T1's CAS fails because the tag moved on");
        check(t1_value == 10, "T1's retry pops 10");
        check(n == 2 && out[0] == 20 && out[1] == 3, "the stack is 20 -> 3");
    }
}

int main(void)
{
    scenario(false);
    scenario(true);
    if (failures) {
        printf("%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    printf("all checks passed\n");
    return EXIT_SUCCESS;
}
