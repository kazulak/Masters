(** A non-negative amount of money in cents.

    [t] is abstract: outside this module it is not an [int], so the only ways
    to obtain a [t] are the functions below. Each of them preserves the
    invariant [0 <= cents], so every [t] in the program is valid by
    construction and no caller ever needs to re-check it. *)

type t

val zero : t

val of_cents : int -> t option
(** [None] for a negative amount: validation happens once, here. *)

val cents : t -> int
val add : t -> t -> t option
(** [None] on integer overflow, which would otherwise wrap to a negative. *)

val sub : t -> t -> t option
(** [None] if the result would be negative (no overdraft). *)

val compare : t -> t -> int
val to_string : t -> string
