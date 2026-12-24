-module(account_tests).
-include_lib("eunit/include/eunit.hrl").

basic_operations_test() ->
    A = account:start(100),
    ?assertEqual(ok, account:deposit(A, 50)),
    ?assertEqual(ok, account:withdraw(A, 30)),
    ?assertEqual({error, insufficient_funds}, account:withdraw(A, 1000)),
    ?assertEqual(120, account:balance(A)),
    ?assertEqual(ok, account:stop(A)).

%% The reply is matched by its unique reference, so an unrelated message
%% already waiting in the caller's mailbox is skipped, not consumed.
selective_receive_test() ->
    A = account:start(10),
    self() ! unrelated,
    ?assertEqual(10, account:balance(A)),
    ?assertEqual(unrelated, receive M -> M after 0 -> none end),
    account:stop(A).

%% Without a supervisor a bad request kills the account for good.
unsupervised_crash_test() ->
    A = account:start(100),
    ?assertMatch({error, {crashed, {function_clause, _}}}, account:deposit(A, -5)),
    ?assertNot(is_process_alive(A)),
    ?assertMatch({error, {crashed, noproc}}, account:balance(A)).

%% With the supervisor the same bad request crashes the account, which is
%% restarted under the same name from its initial balance. The other account
%% is untouched: same process, same balance.
supervised_restart_test() ->
    Sup = account_sup:start([{t1_savings, 100}, {t1_checking, 50}], 5),
    ?assertEqual(ok, account:deposit(t1_savings, 20)),
    ?assertEqual(ok, account:withdraw(t1_checking, 10)),
    Old = whereis(t1_savings),
    Checking = whereis(t1_checking),

    ?assertMatch({error, {crashed, {function_clause, _}}},
                 account:deposit(t1_savings, "ten")),
    New = wait_for_restart(t1_savings, Old),
    ?assertNotEqual(Old, New),
    ?assertEqual(100, account:balance(t1_savings)),   % in-memory state is lost
    ?assertEqual(ok, account:deposit(t1_savings, 1)),

    ?assertEqual(Checking, whereis(t1_checking)),
    ?assertEqual(40, account:balance(t1_checking)),
    ?assertEqual(lists:sort([{t1_savings, New}, {t1_checking, Checking}]),
                 lists:sort(account_sup:which_children(Sup))),
    account_sup:stop(Sup).

%% Several clients hammer one account while the test process sends bad
%% requests to it. Every call of a good client returns: ok, or a clean error
%% if the account crashed while its request was queued; none of them hangs.
%% Between a crash and the restart the name is unregistered, so a client
%% retries on noproc (see retry/2).
clients_keep_working_test() ->
    Sup = account_sup:start([{t2_shared, 0}], 100),
    Parent = self(),
    Clients = [spawn(fun() -> Parent ! {self(), good_client(t2_shared, 200, 0)} end)
               || _ <- lists:seq(1, 4)],
    [account:deposit(t2_shared, bad) || _ <- lists:seq(1, 3)],
    Oks = [receive {C, N} -> N after 5000 -> hung end || C <- Clients],
    ?assert(lists:all(fun is_integer/1, Oks)),
    ?assert(lists:sum(Oks) > 0),
    ?assertEqual(ok, retry(fun() -> account:deposit(t2_shared, 5) end, 100)),
    ?assert(account:balance(t2_shared) >= 5),
    account_sup:stop(Sup).

%% A child that keeps crashing exhausts the restart budget; the supervisor
%% exits and its linked children go down with it.
too_many_restarts_test() ->
    Sup = account_sup:start([{t3_flaky, 0}, {t3_bystander, 0}], 2),
    MRef = erlang:monitor(process, Sup),
    crash_until_gone(t3_flaky, 3),
    receive {'DOWN', MRef, process, Sup, Reason} ->
        ?assertEqual(too_many_restarts, Reason)
    after 2000 -> ?assert(false)
    end,
    timer:sleep(50),
    ?assertEqual(undefined, whereis(t3_bystander)).

%% Helpers

good_client(_Name, 0, Oks) -> Oks;
good_client(Name, N, Oks) ->
    case retry(fun() -> account:deposit(Name, 1) end, 100) of
        ok -> good_client(Name, N - 1, Oks + 1);
        {error, _} -> good_client(Name, N - 1, Oks)   % crashed while serving us
    end.

retry(F, Tries) ->
    case F() of
        {error, noproc} when Tries > 0 -> timer:sleep(10), retry(F, Tries - 1);
        Result -> Result
    end.

crash_until_gone(_Name, 0) -> ok;
crash_until_gone(Name, N) ->
    Old = whereis(Name),
    account:deposit(Name, -1),
    wait_for_restart(Name, Old),
    crash_until_gone(Name, N - 1).

%% Polls for a new process under Name, for at most one second.
wait_for_restart(Name, Old) -> wait_for_restart(Name, Old, 100).

wait_for_restart(_Name, _Old, 0) -> undefined;
wait_for_restart(Name, Old, Tries) ->
    case whereis(Name) of
        Pid when is_pid(Pid), Pid =/= Old -> Pid;
        _ -> timer:sleep(10), wait_for_restart(Name, Old, Tries - 1)
    end.
