(* A tiny expression language: an algebraic data type, a type checker and an
   evaluator. Every [match] below covers every constructor; add a constructor
   to [expr] and the compiler points at each function that forgot it. *)

type ty = TInt | TBool

type expr =
  | Int of int
  | Bool of bool
  | Var of string
  | Add of expr * expr
  | Div of expr * expr
  | Less of expr * expr
  | If of expr * expr * expr
  | Let of string * expr * expr

type value = VInt of int | VBool of bool

(* [Map.Make] is a functor: it takes a module with [compare] and returns an
   immutable map specialised to that key type. *)
module Env = Map.Make (String)

let ( let* ) = Result.bind

let show_ty = function TInt -> "int" | TBool -> "bool"

(* Expected failures are values of type [result], not exceptions: the caller
   cannot use the type without first matching on [Ok] and [Error]. *)
let rec check env e : (ty, string) result =
  let expect want e =
    let* got = check env e in
    if got = want then Ok ()
    else Error (Printf.sprintf "expected %s, got %s" (show_ty want) (show_ty got))
  in
  match e with
  | Int _ -> Ok TInt
  | Bool _ -> Ok TBool
  | Var x -> (
      (* [find_opt] returns [option]: there is no null to forget to test. *)
      match Env.find_opt x env with
      | Some t -> Ok t
      | None -> Error ("unbound variable " ^ x))
  | Add (a, b) | Div (a, b) ->
      let* () = expect TInt a in
      let* () = expect TInt b in
      Ok TInt
  | Less (a, b) ->
      let* () = expect TInt a in
      let* () = expect TInt b in
      Ok TBool
  | If (c, t, f) ->
      let* () = expect TBool c in
      let* tt = check env t in
      let* () = expect tt f in
      Ok tt
  | Let (x, bound, body) ->
      let* tb = check env bound in
      check (Env.add x tb env) body

let typecheck e = check Env.empty e

(* Types rule out [1 + true], but not division by zero: that stays a run-time
   error, reported as [Error]. The remaining [Error] arms are unreachable for
   expressions that passed [typecheck]; the type system of [expr] is not strong
   enough to prove that (a GADT would be), so we still have to write them. *)
let rec eval env e : (value, string) result =
  let int e =
    match eval env e with
    | Ok (VInt n) -> Ok n
    | Ok (VBool _) -> Error "ill-typed: expected int"
    | Error _ as err -> err
  in
  match e with
  | Int n -> Ok (VInt n)
  | Bool b -> Ok (VBool b)
  | Var x -> Option.to_result ~none:("unbound variable " ^ x) (Env.find_opt x env)
  | Add (a, b) ->
      let* x = int a in
      let* y = int b in
      Ok (VInt (x + y))
  | Div (a, b) ->
      let* x = int a in
      let* y = int b in
      if y = 0 then Error "division by zero" else Ok (VInt (x / y))
  | Less (a, b) ->
      let* x = int a in
      let* y = int b in
      Ok (VBool (x < y))
  | If (c, t, f) -> (
      match eval env c with
      | Ok (VBool true) -> eval env t
      | Ok (VBool false) -> eval env f
      | Ok (VInt _) -> Error "ill-typed: expected bool"
      | Error _ as err -> err)
  | Let (x, bound, body) ->
      let* v = eval env bound in
      eval (Env.add x v env) body

(* Check first, run only well-typed programs. *)
let run e =
  let* _ = typecheck e in
  eval Env.empty e
