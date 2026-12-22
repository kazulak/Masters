# GHOST: quantum computing with Qiskit

Notebooks from GHOST meetings (text in Polish).

| Notebook | What it covers |
|---|---|
| [01-qiskit-basics.ipynb](01-qiskit-basics.ipynb) | Qiskit 2.x basics: circuits, gates, measurement, simulation |
| [02-operators.ipynb](02-operators.ipynb) | operators in Qiskit |
| [03-knapsack-brute-force.ipynb](03-knapsack-brute-force.ipynb) | brute-force 0/1 knapsack, the classical baseline for a quantum optimisation |

```bash
pip install -r requirements.txt jupyter
jupyter nbconvert --to notebook --execute --inplace 01-qiskit-basics.ipynb   # re-run from the top
```

`requirements.txt` pins the versions `01-qiskit-basics.ipynb` was last run with.
