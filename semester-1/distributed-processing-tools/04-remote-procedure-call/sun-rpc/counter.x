/* A remote counter. rpcgen turns this into counter.h, the client stubs
 * (counter_clnt.c) and the server dispatcher with main (counter_svc.c). */
program COUNTER {
    version V1 {
        int INCREMENT(int) = 1;   /* add the argument, return the new value */
        int DECREMENT(int) = 2;   /* subtract the argument, return the new value */
        int VALUE(void) = 3;      /* return the value */
    } = 1;
} = 0x20123456;
