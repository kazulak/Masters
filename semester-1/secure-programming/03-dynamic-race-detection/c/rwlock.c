/* Readers share a read-write lock; the writer must hold it in write mode.
 *
 *   ./rwlock write   the writer takes the write lock: no race
 *   ./rwlock read    the writer takes only a read lock: a race
 *
 * ThreadSanitizer models the lock's semantics: a read unlock is not ordered
 * before another read lock (two readers may hold it at once), so the reader's
 * access and the writer's are unordered in every run. */
#include <pthread.h>
#include <string.h>

static pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
static int writer_in_read_mode;
int table;

static void *reader(void *arg) {
    (void)arg;
    pthread_rwlock_rdlock(&rw);
    int k = table;
    pthread_rwlock_unlock(&rw);
    return (void *)(long)k;
}

static void *writer(void *arg) {
    (void)arg;
    if (writer_in_read_mode)
        pthread_rwlock_rdlock(&rw); /* bug: other readers may hold it too */
    else
        pthread_rwlock_wrlock(&rw);
    table = 1;
    pthread_rwlock_unlock(&rw);
    return NULL;
}

int main(int argc, char **argv) {
    writer_in_read_mode = argc > 1 && strcmp(argv[1], "read") == 0;
    pthread_t t1, t2;
    pthread_create(&t1, NULL, reader, NULL);
    pthread_create(&t2, NULL, writer, NULL);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    return 0;
}
