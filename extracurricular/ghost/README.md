# GHOST: quantum computing with Qiskit

Notebooks from GHOST meetings (the notebook text is in Polish).

| Notebook | What it covers |
|---|---|
| [01-qiskit-basics.ipynb](01-qiskit-basics.ipynb) | Qiskit 2.x basics: circuits, gates, measurement, simulation |
| [02-operators.ipynb](02-operators.ipynb) | Operators in Qiskit |
| [03-knapsack-brute-force.ipynb](03-knapsack-brute-force.ipynb) | A brute-force 0/1 knapsack baseline, the classical reference for a quantum optimisation attempt |

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install qiskit numpy matplotlib jupyter
jupyter lab
```

The fixes still to do (barrier, re-run, a pinned `requirements.txt`) are in the [roadmap](../../ROADMAP.md).
