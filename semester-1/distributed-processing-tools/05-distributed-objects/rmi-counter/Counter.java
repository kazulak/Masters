import java.rmi.Remote;
import java.rmi.RemoteException;

/** A remote counter. Every method can fail with RemoteException. */
public interface Counter extends Remote {
    int increment(int amount) throws RemoteException;

    int decrement(int amount) throws RemoteException;

    int value() throws RemoteException;

    void reset() throws RemoteException;
}
