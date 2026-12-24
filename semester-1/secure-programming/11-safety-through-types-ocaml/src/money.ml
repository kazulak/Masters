(* Inside the module [t] is just [int]; the signature in money.mli hides that. *)
type t = int

let zero = 0
let of_cents n = if n < 0 then None else Some n
let cents m = m
let add a b = if a > max_int - b then None else Some (a + b)
let sub a b = if b > a then None else Some (a - b)
let compare = Int.compare
let to_string m = Printf.sprintf "%d.%02d" (m / 100) (m mod 100)
