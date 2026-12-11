/*
 * A counter whose ADD carries a request id (client, seq), so that the server
 * can recognise a call it has already executed.
 */
struct add_args {
    unsigned int client;   /* chosen by the client when it starts */
    unsigned int seq;      /* 1, 2, 3, ...: one per call; a retry repeats it */
    int amount;
};

struct stats {
    int value;             /* the counter */
    int executed;          /* ADD bodies run */
    int replayed;          /* calls answered from the dedup table */
    int distinct;          /* seqs executed at least once (measurement only) */
    int repeated;          /* seqs executed more than once (measurement only) */
};

program LEDGER {
    version LEDGER_V1 {
        int ADD(add_args) = 1;
        stats STATS(void) = 2;
    } = 1;
} = 0x20123457;
