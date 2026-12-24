/*
 * Treiber stack over a fixed array of nodes that are reused.
 *
 * Nodes are named by their index in `nodes[]` instead of by a pointer, and a popped node goes
 * back to a free list (`struct pool`), so the same "address" comes back soon: exactly the
 * situation in which compare-and-swap on the head suffers ABA.
 *
 * The head is one 64-bit word: the low 32 bits hold the index of the top node, the high 32 bits
 * a tag. With `tagged == false` the tag stays 0, so the CAS compares the index alone, like a CAS
 * on a raw pointer (the naive stack). With `tagged == true` every successful CAS increments the
 * tag, so a head that went A -> ... -> A in the meantime no longer compares equal.
 *
 * Every shared field is atomic, so neither variant has a data race: ABA is a logic bug that
 * ThreadSanitizer cannot see.
 */
#ifndef STACK_H
#define STACK_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#define NIL UINT32_MAX
#define MAX_NODES 64

struct node {
    _Atomic uint32_t next; /* index of the node below, or the next free node in a pool */
    _Atomic int value;
};

struct stack {
    _Atomic uint64_t head; /* tag << 32 | index */
    bool tagged;
    struct node nodes[MAX_NODES];
};

/* A free list owned by one thread, linked through `next`. Plays the role of malloc/free. */
struct pool {
    uint32_t top;
};

static inline uint32_t index_of(uint64_t head) { return (uint32_t)head; }
static inline uint32_t tag_of(uint64_t head) { return (uint32_t)(head >> 32); }
static inline uint64_t pack(uint32_t index, uint32_t tag) { return (uint64_t)tag << 32 | index; }

/* The head word to install after a successful CAS from `old`. Unsigned overflow of the tag
 * wraps after 2^32 updates: a thread stalled for exactly that many operations could still be
 * fooled, which is the accepted residual risk of every counter scheme. */
static inline uint64_t successor(const struct stack *s, uint64_t old, uint32_t index)
{
    return pack(index, s->tagged ? tag_of(old) + 1 : 0);
}

static inline void stack_init(struct stack *s, bool tagged)
{
    atomic_init(&s->head, pack(NIL, 0));
    s->tagged = tagged;
    for (uint32_t i = 0; i < MAX_NODES; i++) {
        atomic_init(&s->nodes[i].next, NIL);
        atomic_init(&s->nodes[i].value, 0);
    }
}

/* Give nodes [first, first + count) to a pool. */
static inline void pool_init(struct stack *s, struct pool *p, uint32_t first, uint32_t count)
{
    p->top = NIL;
    for (uint32_t i = first; i < first + count; i++) {
        atomic_store_explicit(&s->nodes[i].next, p->top, memory_order_relaxed);
        p->top = i;
    }
}

static inline uint32_t pool_get(struct stack *s, struct pool *p)
{
    uint32_t i = p->top;
    if (i != NIL)
        p->top = atomic_load_explicit(&s->nodes[i].next, memory_order_relaxed);
    return i;
}

static inline void pool_put(struct stack *s, struct pool *p, uint32_t i)
{
    atomic_store_explicit(&s->nodes[i].next, p->top, memory_order_relaxed);
    p->top = i;
}

static inline void push_node(struct stack *s, uint32_t i)
{
    uint64_t h = atomic_load_explicit(&s->head, memory_order_relaxed);
    do {
        atomic_store_explicit(&s->nodes[i].next, index_of(h), memory_order_relaxed);
        /* Release: a pop that acquires this head sees `next` and `value` written above. Push
         * is immune to ABA: if head went A -> ... -> A, linking the new node to A is still
         * right, because push only uses the head itself. */
    } while (!atomic_compare_exchange_weak_explicit(&s->head, &h, successor(s, h, i),
                                                    memory_order_release, memory_order_relaxed));
}

/* Pop split into its two phases, so a test can interleave them with other operations. */
struct pop_attempt {
    uint64_t head; /* the head word read, tag included */
    uint32_t next; /* what that node's next was at the time of reading */
};

/* Phase 1: read head and the top node's next. Returns false if the stack is empty. */
static inline bool pop_begin(struct stack *s, struct pop_attempt *a)
{
    a->head = atomic_load_explicit(&s->head, memory_order_acquire);
    if (index_of(a->head) == NIL)
        return false;
    /* The node may be popped, freed and reused before we get to the CAS, so this value can be
     * stale. That is harmless only if the CAS then fails. */
    a->next = atomic_load_explicit(&s->nodes[index_of(a->head)].next, memory_order_relaxed);
    return true;
}

/* Phase 2: swing head from the node read in phase 1 to its next. The ABA bug lives here:
 * without a tag, "head is A again" passes for "nothing changed", and the stale `next` is
 * installed as the new head. */
static inline bool pop_commit(struct stack *s, struct pop_attempt *a)
{
    return atomic_compare_exchange_strong_explicit(&s->head, &a->head,
                                                   successor(s, a->head, a->next),
                                                   memory_order_acquire, memory_order_relaxed);
}

static inline uint32_t pop_node(struct stack *s)
{
    struct pop_attempt a;
    while (pop_begin(s, &a)) {
        if (pop_commit(s, &a))
            return index_of(a.head);
    }
    return NIL;
}

static inline bool push(struct stack *s, struct pool *p, int value)
{
    uint32_t i = pool_get(s, p);
    if (i == NIL)
        return false;
    atomic_store_explicit(&s->nodes[i].value, value, memory_order_relaxed);
    push_node(s, i);
    return true;
}

static inline bool pop(struct stack *s, struct pool *p, int *value)
{
    uint32_t i = pop_node(s);
    if (i == NIL)
        return false;
    *value = atomic_load_explicit(&s->nodes[i].value, memory_order_relaxed);
    pool_put(s, p, i); /* the node is free and will be handed out by the next push */
    return true;
}

/* Copy the values from the top down into out[]. Returns how many, or -1 if the list from head
 * visits a node twice (a cycle). Only for quiescent stacks. */
static inline int walk(struct stack *s, int *out, int max)
{
    bool seen[MAX_NODES] = {false};
    int n = 0;
    for (uint32_t i = index_of(atomic_load(&s->head)); i != NIL;
         i = atomic_load_explicit(&s->nodes[i].next, memory_order_relaxed)) {
        if (seen[i])
            return -1;
        seen[i] = true;
        if (n < max)
            out[n] = atomic_load_explicit(&s->nodes[i].value, memory_order_relaxed);
        n++;
    }
    return n;
}

#endif
