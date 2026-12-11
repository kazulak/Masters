--  Semaphores built from protected objects.
--
--  A protected entry has a barrier; a caller waits until the barrier is true
--  and then runs the body with exclusive access. Protected bodies must not
--  block, so they do no I/O: gnat.adc enables pragma Detect_Blocking, which
--  turns a potentially blocking call inside a protected action into
--  Program_Error instead of undefined behaviour.

package Semaphores is

   --  At most one holder.
   protected type Binary_Semaphore is
      entry P;
      procedure V;
   private
      Free : Boolean := True;
   end Binary_Semaphore;

   --  At most Initial holders at a time. V beyond Initial is not checked.
   protected type Counting_Semaphore (Initial : Natural) is
      entry P;
      procedure V;
      function Value return Natural;
   private
      Count : Natural := Initial;
   end Counting_Semaphore;

   --  The generalized semaphore: P (N) takes N units at once, V (N) returns N.
   --  A barrier cannot depend on the caller's N, so P requeues callers that
   --  must wait onto the private entry Retry; every V lets each waiting caller
   --  try once more. A large request can starve while small ones keep
   --  succeeding: this semaphore is not fair.
   protected type General_Semaphore (Initial : Natural) is
      entry P (N : Positive);
      procedure V (N : Positive);
      function Value return Natural;
   private
      entry Retry (N : Positive);
      Count    : Natural := Initial;
      To_Retry : Natural := 0;   --  callers still to retry after the last V
   end General_Semaphore;

end Semaphores;
