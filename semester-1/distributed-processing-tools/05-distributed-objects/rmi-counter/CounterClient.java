import java.rmi.registry.LocateRegistry;
import java.util.Scanner;

/**
 * Calls the remote Counter.
 *
 *   java CounterClient HOST PORT increment|decrement N [TIMES]
 *   java CounterClient HOST PORT value|reset
 *   java CounterClient HOST PORT       commands from stdin: + N, - N, value, reset, quit
 */
public final class CounterClient {
    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("usage: java CounterClient HOST PORT [increment|decrement N [TIMES] | value | reset]");
            System.exit(2);
        }
        Counter counter = (Counter) LocateRegistry.getRegistry(args[0], Integer.parseInt(args[1]))
                .lookup("Counter");

        if (args.length == 2) {
            Scanner in = new Scanner(System.in);
            System.out.print("> ");
            while (in.hasNextLine()) {
                String[] cmd = in.nextLine().trim().split("\\s+");
                switch (cmd[0]) {
                    case "+" -> System.out.println(counter.increment(Integer.parseInt(cmd[1])));
                    case "-" -> System.out.println(counter.decrement(Integer.parseInt(cmd[1])));
                    case "value" -> System.out.println(counter.value());
                    case "reset" -> counter.reset();
                    case "quit" -> { return; }
                    case "" -> { }
                    default -> System.out.println("commands: + N, - N, value, reset, quit");
                }
                System.out.print("> ");
            }
            return;
        }

        int result = switch (args[2]) {
            case "value" -> counter.value();
            case "reset" -> { counter.reset(); yield 0; }
            case "increment", "decrement" -> {
                int amount = Integer.parseInt(args[3]);
                int times = args.length > 4 ? Integer.parseInt(args[4]) : 1;
                int v = 0;
                for (int i = 0; i < times; i++)
                    v = args[2].equals("increment") ? counter.increment(amount) : counter.decrement(amount);
                yield v;
            }
            default -> throw new IllegalArgumentException("unknown command: " + args[2]);
        };
        System.out.println(result);
    }
}
