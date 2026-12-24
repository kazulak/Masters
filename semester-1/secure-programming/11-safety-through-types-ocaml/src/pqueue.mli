(** A persistent FIFO queue. Values are immutable: [push] and [pop] return a
    new queue and leave the old one unchanged and still usable. *)

type 'a t

val empty : 'a t
val is_empty : 'a t -> bool
val push : 'a -> 'a t -> 'a t
val pop : 'a t -> ('a * 'a t) option
(** [None] on the empty queue, instead of a null or an exception. *)

val of_list : 'a list -> 'a t
val to_list : 'a t -> 'a list
val map : ('a -> 'b) -> 'a t -> 'b t
val fold : ('acc -> 'a -> 'acc) -> 'acc -> 'a t -> 'acc
