using CustomLocks;
using Xunit;

public class FairReadWriteLockTests
{
    // A writer holds the lock; a reader and then a second writer queue up behind
    // it. When the first writer releases, both must get the lock in turn. With
    // Monitor.Pulse, only the first waiter (the reader) was woken; it waited
    // again because a writer was waiting, and that writer was never woken.
    [Fact]
    public void WriterQueuedBehindAReaderIsWoken()
    {
        var rw = new FairReadWriteLock();
        rw.WriteLock();
        var reader = Task.Run(() => { rw.ReadLock(); rw.ReadUnlock(); });
        Thread.Sleep(200);                              // the reader is waiting
        var writer = Task.Run(() => { rw.WriteLock(); rw.WriteUnlock(); });
        Thread.Sleep(200);                              // the second writer is waiting
        rw.WriteUnlock();

        Assert.True(Task.WaitAll(new[] { reader, writer }, TimeSpan.FromSeconds(5)),
                    "a waiting thread was never woken");
    }

    // Many readers and writers: every operation finishes, and a writer is never
    // inside together with anyone else.
    [Fact]
    public void ReadersAndWritersFinishWithoutOverlap()
    {
        var rw = new FairReadWriteLock();
        int readers = 0, writers = 0, violations = 0;
        var tasks = new List<Task>();
        for (int t = 0; t < 8; t++)
            tasks.Add(Task.Run(() =>
            {
                for (int i = 0; i < 200; i++)
                {
                    rw.ReadLock();
                    Interlocked.Increment(ref readers);
                    if (Volatile.Read(ref writers) != 0) Interlocked.Increment(ref violations);
                    Thread.SpinWait(50);
                    Interlocked.Decrement(ref readers);
                    rw.ReadUnlock();
                }
            }));
        for (int t = 0; t < 4; t++)
            tasks.Add(Task.Run(() =>
            {
                for (int i = 0; i < 100; i++)
                {
                    rw.WriteLock();
                    if (Interlocked.Increment(ref writers) != 1 || Volatile.Read(ref readers) != 0)
                        Interlocked.Increment(ref violations);
                    Thread.SpinWait(50);
                    Interlocked.Decrement(ref writers);
                    rw.WriteUnlock();
                }
            }));

        Assert.True(Task.WaitAll(tasks.ToArray(), TimeSpan.FromSeconds(30)), "some thread hung");
        Assert.Equal(0, violations);
    }
}
