--  Checks each semaphore and buffer with several tasks and prints one line
--  per check. The exit status is 1 if any check fails.
--
--  A protected Occupancy object records how many units are in use inside the
--  guarded section and the highest number seen; a semaphore is correct if
--  that maximum never exceeds what it allows.

with Ada.Command_Line;
with Ada.Text_IO; use Ada.Text_IO;
with Buffers;
with Semaphores;

procedure Demo is

   Failed : Boolean := False;

   procedure Check (Name : String; OK : Boolean; Detail : String) is
   begin
      Put_Line ((if OK then "ok   " else "FAIL ") & Name & ": " & Detail);
      Failed := Failed or not OK;
   end Check;

   protected type Occupancy is
      procedure Enter (Units : Positive);
      procedure Leave (Units : Positive);
      function Max return Natural;
   private
      In_Use, Peak : Natural := 0;
   end Occupancy;

   protected body Occupancy is
      procedure Enter (Units : Positive) is
      begin
         In_Use := In_Use + Units;
         Peak := Natural'Max (Peak, In_Use);
      end Enter;

      procedure Leave (Units : Positive) is
      begin
         In_Use := In_Use - Units;
      end Leave;

      function Max return Natural is (Peak);
   end Occupancy;

   procedure Binary_Test is
      Sem  : Semaphores.Binary_Semaphore;
      Room : Occupancy;
      task type Worker;
      task body Worker is
      begin
         for I in 1 .. 20 loop
            Sem.P;
            Room.Enter (1);
            delay 0.001;
            Room.Leave (1);
            Sem.V;
         end loop;
      end Worker;
   begin
      declare
         Workers : array (1 .. 5) of Worker;
      begin
         null;   --  the block waits here until all workers finish
      end;
      Check ("binary semaphore", Room.Max = 1,
             "at most" & Natural'Image (Room.Max) & " of 5 tasks inside at once");
   end Binary_Test;

   procedure Counting_Test is
      Sem  : Semaphores.Counting_Semaphore (3);
      Room : Occupancy;
      task type Worker;
      task body Worker is
      begin
         for I in 1 .. 10 loop
            Sem.P;
            Room.Enter (1);
            delay 0.002;
            Room.Leave (1);
            Sem.V;
         end loop;
      end Worker;
   begin
      declare
         Workers : array (1 .. 6) of Worker;
      begin
         null;
      end;
      Check ("counting semaphore (3)", Room.Max in 1 .. 3 and Sem.Value = 3,
             "at most" & Natural'Image (Room.Max) & " of 6 tasks inside at once");
   end Counting_Test;

   procedure General_Test is
      Sem  : Semaphores.General_Semaphore (5);
      Room : Occupancy;
      task type Worker (Units : Positive);
      task body Worker is
      begin
         for I in 1 .. 10 loop
            Sem.P (Units);
            Room.Enter (Units);
            delay 0.002;
            Room.Leave (Units);
            Sem.V (Units);
         end loop;
      end Worker;
   begin
      declare
         W1 : Worker (1);
         W2 : Worker (2);
         W3 : Worker (3);
         W4 : Worker (2);
      begin
         null;
      end;
      Check ("general semaphore (5)", Room.Max <= 5 and Sem.Value = 5,
             "at most" & Natural'Image (Room.Max) & " of 5 units in use at once");
   end General_Test;

   --  Three producers put 1 .. 100 each; three consumers get 100 items each.
   generic
      Name : String;
      with procedure Put (Item : Integer);
      with procedure Get (Item : out Integer);
   procedure Buffer_Test;

   procedure Buffer_Test is
      protected Totals is
         procedure Add (Item : Integer);
         function Sum return Natural;
         function Count return Natural;
      private
         S, C : Natural := 0;
      end Totals;

      protected body Totals is
         procedure Add (Item : Integer) is
         begin
            S := S + Item;
            C := C + 1;
         end Add;
         function Sum return Natural is (S);
         function Count return Natural is (C);
      end Totals;

      task type Producer;
      task body Producer is
      begin
         for I in 1 .. 100 loop
            Put (I);
         end loop;
      end Producer;

      task type Consumer;
      task body Consumer is
         Item : Integer;
      begin
         for I in 1 .. 100 loop
            Get (Item);
            Totals.Add (Item);
         end loop;
      end Consumer;
   begin
      declare
         P : array (1 .. 3) of Producer;
         C : array (1 .. 3) of Consumer;
      begin
         null;
      end;
      Check (Name, Totals.Count = 300 and Totals.Sum = 3 * 5050,
             Natural'Image (Totals.Count) & " items, sum" & Natural'Image (Totals.Sum));
   end Buffer_Test;

   PB : Buffers.Protected_Buffer;
   TB : Buffers.Task_Buffer;

   procedure Put_P (Item : Integer) is begin PB.Put (Item); end Put_P;
   procedure Get_P (Item : out Integer) is begin PB.Get (Item); end Get_P;
   procedure Put_T (Item : Integer) is begin TB.Put (Item); end Put_T;
   procedure Get_T (Item : out Integer) is begin TB.Get (Item); end Get_T;

   procedure Protected_Buffer_Test is new Buffer_Test ("protected buffer", Put_P, Get_P);
   procedure Task_Buffer_Test is new Buffer_Test ("rendezvous buffer", Put_T, Get_T);

begin
   Binary_Test;
   Counting_Test;
   General_Test;
   Protected_Buffer_Test;
   Task_Buffer_Test;
   TB.Stop;
   if Failed then
      Ada.Command_Line.Set_Exit_Status (Ada.Command_Line.Failure);
   end if;
end Demo;
