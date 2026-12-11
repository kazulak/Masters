/* One producer, one consumer and a buffer with a single slot.
 *
 * The slot is either full or empty; `full` records which. The producer waits
 * on `slot_empty`, the consumer on `slot_full`. After the last item the
 * producer sends END through the same slot, so it must wait for the slot to be
 * empty first, like any other item.
 */
#include <pthread.h>
#include <stdio.h>

#define ITEMS 99
#define END (-1)

static int slot;
static int full = 0;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t slot_empty = PTHREAD_COND_INITIALIZER;
static pthread_cond_t slot_full = PTHREAD_COND_INITIALIZER;

static void put(int value)
{
    pthread_mutex_lock(&lock);
    while (full)
        pthread_cond_wait(&slot_empty, &lock);
    slot = value;
    full = 1;
    pthread_cond_signal(&slot_full);
    pthread_mutex_unlock(&lock);
}

static int get(void)
{
    pthread_mutex_lock(&lock);
    while (!full)
        pthread_cond_wait(&slot_full, &lock);
    int value = slot;
    full = 0;
    pthread_cond_signal(&slot_empty);
    pthread_mutex_unlock(&lock);
    return value;
}

static void *producer(void *arg)
{
    (void)arg;
    for (int i = 1; i <= ITEMS; i++)
        put(i);
    put(END);
    return NULL;
}

static void *consumer(void *arg)
{
    (void)arg;
    for (int value; (value = get()) != END;)
        printf("%d\n", value);
    return NULL;
}

int main(void)
{
    pthread_t p, c;
    pthread_create(&p, NULL, producer, NULL);
    pthread_create(&c, NULL, consumer, NULL);
    pthread_join(p, NULL);
    pthread_join(c, NULL);
    return 0;
}
