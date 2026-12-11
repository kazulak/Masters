/* Two producers put sequences of SEQ items; two consumers take up to SEQ items.
 *
 * A sequence goes into the buffer in one step: put() waits until SEQ slots are
 * free and copies the whole sequence while it holds the lock, so the items of
 * one sequence are never interleaved with another producer's. get() takes
 * whatever is there, up to SEQ items, in one step as well.
 *
 * Each consumer prints "position value", where position is the order in which
 * items left the buffer. Sorted by position, every sequence appears unbroken.
 */
#include <pthread.h>
#include <stdio.h>

#define SIZE 10
#define SEQ 3
#define ITEMS 99            /* per producer, a multiple of SEQ */
#define PRODUCERS 2
#define CONSUMERS 2

static int buf[SIZE];
static int in = 0, out = 0, count = 0;
static int taken = 0;       /* items removed so far: the next position */
static int producers_left = PRODUCERS;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t space = PTHREAD_COND_INITIALIZER;
static pthread_cond_t items = PTHREAD_COND_INITIALIZER;

static void put(const int *seq, int n)
{
    pthread_mutex_lock(&lock);
    while (SIZE - count < n)
        pthread_cond_wait(&space, &lock);
    for (int i = 0; i < n; i++) {
        buf[in] = seq[i];
        in = (in + 1) % SIZE;
    }
    count += n;
    pthread_cond_broadcast(&items);
    pthread_mutex_unlock(&lock);
}

/* Returns how many items were taken; 0 once the producers are done. */
static int get(int *dst, int *first_position, int max)
{
    pthread_mutex_lock(&lock);
    while (count == 0 && producers_left > 0)
        pthread_cond_wait(&items, &lock);
    int n = count < max ? count : max;
    for (int i = 0; i < n; i++) {
        dst[i] = buf[out];
        out = (out + 1) % SIZE;
    }
    count -= n;
    *first_position = taken;
    taken += n;
    /* Producers wait for different amounts of space, so wake them all. */
    pthread_cond_broadcast(&space);
    pthread_mutex_unlock(&lock);
    return n;
}

static void *producer(void *arg)
{
    int base = *(int *)arg * 1000;
    int seq[SEQ];
    for (int i = 0; i < ITEMS; i += SEQ) {
        for (int j = 0; j < SEQ; j++)
            seq[j] = base + i + j;
        put(seq, SEQ);
    }
    pthread_mutex_lock(&lock);
    if (--producers_left == 0)
        pthread_cond_broadcast(&items);
    pthread_mutex_unlock(&lock);
    return NULL;
}

static void *consumer(void *arg)
{
    (void)arg;
    int got[SEQ], position;
    for (int n; (n = get(got, &position, SEQ)) > 0;)
        for (int i = 0; i < n; i++)
            printf("%d %d\n", position + i, got[i]);
    return NULL;
}

int main(void)
{
    pthread_t producers[PRODUCERS], consumers[CONSUMERS];
    int ids[PRODUCERS];
    for (int i = 0; i < PRODUCERS; i++) {
        ids[i] = i + 1;
        pthread_create(&producers[i], NULL, producer, &ids[i]);
    }
    for (int i = 0; i < CONSUMERS; i++)
        pthread_create(&consumers[i], NULL, consumer, NULL);
    for (int i = 0; i < PRODUCERS; i++)
        pthread_join(producers[i], NULL);
    for (int i = 0; i < CONSUMERS; i++)
        pthread_join(consumers[i], NULL);
    return 0;
}
