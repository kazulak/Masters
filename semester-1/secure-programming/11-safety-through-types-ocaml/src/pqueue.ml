(* Okasaki's two-list queue: [front] in order, [back] reversed. Invariant:
   [front] is empty only if the whole queue is empty, so [pop] never has to
   look at [back] except to refill [front]. Amortised O(1) per operation for
   single-threaded use. *)
type 'a t = { front : 'a list; back : 'a list }

let empty = { front = []; back = [] }
let is_empty q = q.front = []

(* Restore the invariant: the only place that reverses [back]. *)
let norm = function
  | { front = []; back } -> { front = List.rev back; back = [] }
  | q -> q

let push x q = norm { q with back = x :: q.back }

let pop q =
  match q.front with
  | [] -> None
  | x :: front -> Some (x, norm { q with front })

let of_list xs = { front = xs; back = [] }
let to_list q = q.front @ List.rev q.back
let map f q = { front = List.map f q.front; back = List.map f q.back }
let fold f acc q = List.fold_left f acc (to_list q)
