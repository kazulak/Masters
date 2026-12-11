--  Two bounded buffers of integers with the same behaviour.
--
--  Protected_Buffer is a protected object: the barriers "when not full" and
--  "when not empty" do the waiting. Task_Buffer is a server task: it accepts
--  Put only while there is room and Get only while there is an item, and the
--  caller waits in the rendezvous until the task accepts.

package Buffers is

   Capacity : constant := 4;
   type Slots is array (0 .. Capacity - 1) of Integer;

   protected type Protected_Buffer is
      entry Put (Item : Integer);
      entry Get (Item : out Integer);
   private
      Data          : Slots;
      First, Length : Natural := 0;
   end Protected_Buffer;

   task type Task_Buffer is
      entry Put (Item : Integer);
      entry Get (Item : out Integer);
      entry Stop;
   end Task_Buffer;

end Buffers;
