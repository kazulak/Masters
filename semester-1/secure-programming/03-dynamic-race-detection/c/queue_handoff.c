/* T1 fills a job, hands it over through a locked one-slot queue; T2 owns it after.
 *
 * Correct, but no lock is held on both sides of the job's accesses, so Eraser
 * reports it. The unlock in T1 and the lock in T2 order T1's write before
 * T2's, so ThreadSanitizer, a happens-before detector, stays silent. */
#include <pthread.h>

struct job { int stage; };

static pthread_mutex_t q = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t nonempty = PTHREAD_COND_INITIALIZER;
static struct job *slot; /* the queue, protected by q */
struct job job;

static void *producer(void *arg) {
    (void)arg;
    job.stage = 1; /* no lock: only T1 knows the job yet */
    pthread_mutex_lock(&q);
    slot = &job;
    pthread_cond_signal(&nonempty);
    pthread_mutex_unlock(&q);
    return NULL;
}

static void *consumer(void *arg) {
    (void)arg;
    pthread_mutex_lock(&q);
    while (slot == NULL)
        pthread_cond_wait(&nonempty, &q);
    struct job *mine = slot;
    slot = NULL;
    pthread_mutex_unlock(&q);
    mine->stage++; /* no lock: T2 is now the only user */
    return NULL;
}

int main(void) {
    pthread_t t1, t2;
    pthread_create(&t2, NULL, consumer, NULL);
    pthread_create(&t1, NULL, producer, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
