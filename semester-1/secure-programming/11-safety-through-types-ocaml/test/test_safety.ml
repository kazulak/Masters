open Safety

let expr () =
  let open Expr in
  let prog = Let ("x", Int 10, If (Less (Var "x", Int 20), Add (Var "x", Int 1), Int 0)) in
  assert (typecheck prog = Ok TInt);
  assert (run prog = Ok (VInt 11));
  (* Type errors are rejected before anything runs. *)
  assert (typecheck (Add (Int 1, Bool true)) = Error "expected int, got bool");
  assert (typecheck (If (Int 1, Int 2, Int 3)) = Error "expected bool, got int");
  assert (typecheck (If (Bool true, Int 2, Bool false)) = Error "expected int, got bool");
  assert (typecheck (Var "y") = Error "unbound variable y");
  (* Scoping: the inner binding shadows, the outer one is untouched. *)
  assert (run (Let ("x", Int 1, Add (Let ("x", Int 5, Var "x"), Var "x"))) = Ok (VInt 6));
  (* Well-typed is not the same as error-free. *)
  assert (typecheck (Div (Int 1, Int 0)) = Ok TInt);
  assert (run (Div (Int 1, Int 0)) = Error "division by zero")

let money () =
  let cents_of = function Some m -> Money.cents m | None -> -1 in
  assert (Money.of_cents (-5) = None);
  let m = Option.get (Money.of_cents 1050) in
  assert (Money.to_string m = "10.50");
  assert (cents_of (Money.sub m (Option.get (Money.of_cents 50))) = 1000);
  (* No overdraft and no overflow: both would break [cents >= 0]. *)
  assert (Money.sub Money.zero m = None);
  assert (Money.add (Option.get (Money.of_cents max_int)) m = None);
  (* Whatever sequence of operations, every Money.t stays non-negative. *)
  let rec walk acc i =
    if i = 1000 then acc
    else
      let d = Option.get (Money.of_cents ((i * 37) mod 500)) in
      let acc = if i mod 3 = 0 then Option.value (Money.sub acc d) ~default:acc
                else Option.value (Money.add acc d) ~default:acc in
      assert (Money.cents acc >= 0);
      walk acc (i + 1)
  in
  ignore (walk Money.zero 0)

let pqueue () =
  let q0 = Pqueue.of_list [ 1; 2; 3 ] in
  let q1 = Pqueue.push 4 q0 in
  let x, q2 = Option.get (Pqueue.pop q1) in
  assert (x = 1);
  (* Persistence: every earlier version is still intact. *)
  assert (Pqueue.to_list q0 = [ 1; 2; 3 ]);
  assert (Pqueue.to_list q1 = [ 1; 2; 3; 4 ]);
  assert (Pqueue.to_list q2 = [ 2; 3; 4 ]);
  assert (Pqueue.pop Pqueue.empty = None);
  assert (Pqueue.fold ( + ) 0 (Pqueue.map (fun x -> x * 10) q1) = 100);
  (* FIFO order across the front/back boundary. *)
  let q = List.fold_left (fun q x -> Pqueue.push x q) Pqueue.empty [ 1; 2; 3; 4; 5 ] in
  let rec drain q acc =
    match Pqueue.pop q with None -> List.rev acc | Some (x, q) -> drain q (x :: acc)
  in
  assert (drain q [] = [ 1; 2; 3; 4; 5 ])

(* Immutable data can be shared between OCaml 5 domains (parallel threads)
   without locks: nobody can write to it, so there is nothing to race on.
   Every domain drains the same queue value and sees all of it. *)
let shared_across_domains () =
  let q = Pqueue.of_list (List.init 10_000 Fun.id) in
  let drain () =
    let rec go q acc = match Pqueue.pop q with None -> acc | Some (x, q) -> go q (acc + x) in
    go q 0
  in
  let domains = List.init 4 (fun _ -> Domain.spawn drain) in
  let expected = 10_000 * 9_999 / 2 in
  List.iter (fun d -> assert (Domain.join d = expected)) domains

let () =
  expr ();
  money ();
  pqueue ();
  shared_across_domains ();
  print_endline "all tests passed"
