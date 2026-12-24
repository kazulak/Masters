%% A hand-written supervisor: the idea behind OTP's supervisor, in plain
%% Erlang. It starts each account linked to itself and registers it under a
%% name. Because it traps exits, a crashing child does not kill it; the crash
%% arrives as an {'EXIT', Pid, Reason} message, and the supervisor starts a
%% fresh copy of the child from its initial state.
-module(account_sup).
-export([start/2, which_children/1, stop/1]).

%% Children: [{Name, InitialBalance}]. After MaxRestarts restarts in total
%% the supervisor gives up and exits, taking the children with it: a child
%% that crashes again right after every restart is a bug that restarting
%% cannot fix, and looping forever would hide it.
%%
%% start/2 waits until every child is running and registered, so the caller
%% can use the names right away (OTP's start_link is synchronous too).
start(Children, MaxRestarts) ->
    Parent = self(),
    Sup = spawn(fun() -> init(Parent, Children, MaxRestarts) end),
    receive {Sup, started} -> Sup end.

which_children(Sup) -> account:call(Sup, which_children).

stop(Sup) -> account:call(Sup, stop).

init(Parent, Specs, MaxRestarts) ->
    process_flag(trap_exit, true),     % exit signals become messages
    Children = [start_child(Spec) || Spec <- Specs],
    Parent ! {self(), started},
    loop(Children, MaxRestarts).

start_child({Name, Balance} = Spec) ->
    Pid = account:start_link(Balance),
    register(Name, Pid),
    {Pid, Spec}.

loop(Children, RestartsLeft) ->
    receive
        {'EXIT', Pid, normal} ->
            %% A child that stopped on purpose is not restarted.
            loop(lists:keydelete(Pid, 1, Children), RestartsLeft);
        {'EXIT', Pid, Reason} ->
            case lists:keyfind(Pid, 1, Children) of
                false ->
                    loop(Children, RestartsLeft);
                {Pid, {Name, _} = Spec} when RestartsLeft > 0 ->
                    %% Restart first, log afterwards: until the new process
                    %% is registered, callers of Name get {error, noproc}.
                    Child = start_child(Spec),
                    io:format("account_sup: ~p crashed (~p), restarted~n",
                              [Name, short(Reason)]),
                    loop(lists:keyreplace(Pid, 1, Children, Child),
                         RestartsLeft - 1);
                {Pid, _} ->
                    %% Abnormal exit of a process that traps no exits kills
                    %% every process linked to it: all remaining children.
                    exit(too_many_restarts)
            end;
        {call, From, Ref, which_children} ->
            From ! {Ref, [{Name, Pid} || {Pid, {Name, _}} <- Children]},
            loop(Children, RestartsLeft);
        {call, From, Ref, stop} ->
            [exit(Pid, shutdown) || {Pid, _} <- Children],
            From ! {Ref, ok}
    end.

short({Reason, _Stacktrace}) -> Reason;
short(Reason) -> Reason.
