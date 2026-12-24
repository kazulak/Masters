%% Armstrong's process ring: N processes, each knowing only the next one,
%% pass a token around the ring M times (N * M messages in total).
%% Usage: erl -noshell -eval 'ring:main([1000, 10000, 100000]), halt().'
-module(ring).
-export([main/1, run/2]).

-define(ROUNDS, 10).

main(Ns) ->
    io:format("erlang  ~-8s ~8s ~10s ~14s ~12s~n",
              ["", "N", "spawn ms", "us/process", "ns/message"]),
    [report(N, ?ROUNDS) || N <- Ns],
    ok.

report(N, M) ->
    {SpawnUs, PassUs, Hops} = run(N, M),
    Hops =:= N * M orelse error({wrong_count, Hops, N * M}),   % correctness check
    io:format("erlang  ~-8s ~8B ~10.1f ~14.2f ~12.1f~n",
              ["process", N, SpawnUs / 1000, SpawnUs / N, PassUs * 1000 / Hops]).

%% Returns {spawn time us, token time us, hops counted by the token}.
run(N, M) ->
    T0 = erlang:monotonic_time(microsecond),
    Pids = [spawn(fun wait_for_next/0) || _ <- lists:seq(1, N)],
    [P ! {next, Next} || {P, Next} <- lists:zip(Pids, tl(Pids) ++ [hd(Pids)])],
    T1 = erlang:monotonic_time(microsecond),
    hd(Pids) ! {token, 0, N * M, self()},
    Hops = receive {done, H} -> H end,
    T2 = erlang:monotonic_time(microsecond),
    [P ! stop || P <- Pids],
    {T1 - T0, T2 - T1, Hops}.

wait_for_next() ->
    receive {next, Next} -> node_loop(Next) end.

%% The token counts its own hops; the process making the last hop reports
%% to the caller instead of forwarding.
node_loop(Next) ->
    receive
        {token, Hops, Total, Main} when Hops + 1 =:= Total ->
            Main ! {done, Hops + 1},
            node_loop(Next);
        {token, Hops, Total, Main} ->
            Next ! {token, Hops + 1, Total, Main},
            node_loop(Next);
        stop ->
            ok
    end.
