import java.rmi.Remote;
import java.rmi.RemoteException;

/** A bounded buffer shared by remote producers and consumers. */
public interface RemoteBuffer extends Remote {
    void put(int value) throws RemoteException, InterruptedException;

    int get() throws RemoteException, InterruptedException;
}
