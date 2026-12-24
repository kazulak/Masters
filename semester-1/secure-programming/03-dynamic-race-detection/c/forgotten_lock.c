/* T1 increments the counter under m, T2 forgets the lock: a data race.
 *
 * T2 never acquires anything, so no happens-before edge links its access to
 * T1's, whichever thread runs first. ThreadSanitizer reports it in every run,
 * even when the two increments are far apart in time. */
#include <pthread.h>

static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
long counter;

static void *careful(void *arg) {
    (void)arg;
    pthread_mutex_lock(&m);
    counter++;
    pthread_mutex_unlock(&m);
    return NULL;
}

static void *careless(void *arg) {
    (void)arg;
    counter++; /* bug: m is not held */
    return NULL;
}

int main(void) {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, careful, NULL);
    pthread_create(&t2, NULL, careless, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
