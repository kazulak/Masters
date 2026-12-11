package body Semaphores is

   protected body Binary_Semaphore is
      entry P when Free is
      begin
         Free := False;
      end P;

      procedure V is
      begin
         Free := True;
      end V;
   end Binary_Semaphore;

   protected body Counting_Semaphore is
      entry P when Count > 0 is
      begin
         Count := Count - 1;
      end P;

      procedure V is
      begin
         Count := Count + 1;
      end V;

      function Value return Natural is (Count);
   end Counting_Semaphore;

   protected body General_Semaphore is
      entry P (N : Positive) when True is
      begin
         if N <= Count then
            Count := Count - N;
         else
            requeue Retry;
         end if;
      end P;

      entry Retry (N : Positive) when To_Retry > 0 is
      begin
         To_Retry := To_Retry - 1;
         if N <= Count then
            Count := Count - N;
         else
            requeue Retry;
         end if;
      end Retry;

      procedure V (N : Positive) is
      begin
         Count := Count + N;
         To_Retry := Retry'Count;
      end V;

      function Value return Natural is (Count);
   end General_Semaphore;

end Semaphores;
