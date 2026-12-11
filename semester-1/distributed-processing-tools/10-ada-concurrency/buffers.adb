package body Buffers is

   protected body Protected_Buffer is
      entry Put (Item : Integer) when Length < Capacity is
      begin
         Data ((First + Length) mod Capacity) := Item;
         Length := Length + 1;
      end Put;

      entry Get (Item : out Integer) when Length > 0 is
      begin
         Item := Data (First);
         First := (First + 1) mod Capacity;
         Length := Length - 1;
      end Get;
   end Protected_Buffer;

   task body Task_Buffer is
      Data          : Slots;
      First, Length : Natural := 0;
   begin
      loop
         select
            when Length < Capacity =>
               accept Put (Item : Integer) do
                  Data ((First + Length) mod Capacity) := Item;
               end Put;
               Length := Length + 1;
         or
            when Length > 0 =>
               accept Get (Item : out Integer) do
                  Item := Data (First);
               end Get;
               First := (First + 1) mod Capacity;
               Length := Length - 1;
         or
            accept Stop;
            exit;
         end select;
      end loop;
   end Task_Buffer;

end Buffers;
