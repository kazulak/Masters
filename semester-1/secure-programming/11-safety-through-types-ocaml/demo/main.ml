open Safety

let show = function
  | Ok (Expr.VInt n) -> string_of_int n
  | Ok (Expr.VBool b) -> string_of_bool b
  | Error msg -> "error: " ^ msg

let () =
  let open Expr in
  print_endline "-- expressions: type checked, then evaluated";
  List.iter
    (fun (src, e) -> Printf.printf "%-40s => %s\n" src (show (run e)))
    [
      ("let x = 10 in if x < 20 then x+1 else 0",
       Let ("x", Int 10, If (Less (Var "x", Int 20), Add (Var "x", Int 1), Int 0)));
      ("1 + true", Add (Int 1, Bool true));
      ("if 1 then 2 else 3", If (Int 1, Int 2, Int 3));
      ("y + 1", Add (Var "y", Int 1));
      ("10 / 0", Div (Int 10, Int 0));
    ];
  print_endline "-- money: invalid values cannot be constructed";
  let print_money label = function
    | Some m -> Printf.printf "%-40s => %s\n" label (Money.to_string m)
    | None -> Printf.printf "%-40s => rejected\n" label
  in
  print_money "of_cents (-500)" (Money.of_cents (-500));
  let balance = Option.get (Money.of_cents 2_000) in
  print_money "20.00 - 5.00" (Option.bind (Money.of_cents 500) (Money.sub balance));
  print_money "20.00 - 50.00" (Option.bind (Money.of_cents 5_000) (Money.sub balance));
  print_endline "-- persistent queue: old versions stay valid";
  let to_s q = String.concat "," (List.map string_of_int (Pqueue.to_list q)) in
  let q0 = Pqueue.of_list [ 1; 2; 3 ] in
  let q1 = Pqueue.push 4 q0 in
  match Pqueue.pop q1 with
  | Some (x, q2) -> Printf.printf "q0=[%s] q1=[%s] pop q1 -> %d, q2=[%s]\n" (to_s q0) (to_s q1) x (to_s q2)
  | None -> print_endline "q1 is empty"
