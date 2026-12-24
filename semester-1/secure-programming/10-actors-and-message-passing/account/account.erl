%% A bank account as a process. The balance lives only in the argument of
%% loop/1: nobody else can read or write it, so there is nothing to lock.
%% Every change is a message, handled one at a time from the mailbox.
-module(account).
-export([start/1, start_link/1, call/2, stop/1]).
-export([balance/1, deposit/2, withdraw/2]).

start(Balance) -> spawn(fun() -> loop(Balance) end).

%% Same, but linked to the caller: if one of the two dies abnormally, the
%% other gets an exit signal. A supervisor uses this to notice crashes.
start_link(Balance) -> spawn_link(fun() -> loop(Balance) end).

balance(Account) -> call(Account, balance).
deposit(Account, Amount) -> call(Account, {deposit, Amount}).
withdraw(Account, Amount) -> call(Account, {withdraw, Amount}).

stop(Account) -> call(Account, stop).

%% Request/reply on top of asynchronous `!`. The monitor reference is unique,
%% so the reply is tagged with it and the selective receive below picks
%% exactly that reply, leaving any other message in the caller's mailbox.
%% The monitor also turns "the server died" into a message, so a crash while
%% serving our request cannot leave us waiting forever.
call(Name, Request) when is_atom(Name) ->
    case whereis(Name) of
        undefined -> {error, noproc};    % e.g. between a crash and the restart
        Pid -> call(Pid, Request)
    end;
call(Pid, Request) ->
    Ref = erlang:monitor(process, Pid),
    Pid ! {call, self(), Ref, Request},
    receive
        {Ref, Reply} ->
            erlang:demonitor(Ref, [flush]),
            Reply;
        {'DOWN', Ref, process, Pid, Reason} ->
            {error, {crashed, Reason}}
    after 1000 ->
        erlang:demonitor(Ref, [flush]),
        {error, timeout}
    end.

loop(Balance) ->
    receive
        {call, From, Ref, stop} ->
            From ! {Ref, ok};                 % no recursive call: the process ends
        {call, From, Ref, Request} ->
            {Reply, NewBalance} = handle(Request, Balance),
            From ! {Ref, Reply},
            loop(NewBalance)
    end.

%% Expected outcomes, such as not enough money, are ordinary replies.
%% Requests that make no sense (a negative or non-numeric amount, an unknown
%% operation) match no clause: the process crashes with function_clause
%% instead of guessing. That is "let it crash": the account code stays
%% free of defensive checks and a supervisor deals with the failure.
handle(balance, Balance) ->
    {Balance, Balance};
handle({deposit, Amount}, Balance) when is_integer(Amount), Amount > 0 ->
    {ok, Balance + Amount};
handle({withdraw, Amount}, Balance) when is_integer(Amount), Amount > 0, Amount =< Balance ->
    {ok, Balance - Amount};
handle({withdraw, Amount}, Balance) when is_integer(Amount), Amount > 0 ->
    {{error, insufficient_funds}, Balance}.
