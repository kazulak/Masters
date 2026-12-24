/* Figure 1 of the Eraser paper: each thread holds a lock, but not the same one.
 *
 * Releasing mu1 orders nothing with a later acquire of mu2, so the two
 * increments are unordered in every run and ThreadSanitizer reports them. */
#include <pthread.h>

static pthread_mutex_t mu1 = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t mu2 = PTHREAD_MUTEX_INITIALIZER;
long v;

static void *with_lock(void *lock) {
    pthread_mutex_lock(lock);
    v++;
    pthread_mutex_unlock(lock);
    return NULL;
}

int main(void) {
    pthread_t t1, t2;
    pthread_create(&t1, NULL, with_lock, &mu1);
    pthread_create(&t2, NULL, with_lock, &mu2); /* bug: should be mu1 */
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
