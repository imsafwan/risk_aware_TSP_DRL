# Risk-Aware Energy-Constrained UAV-UGV Cooperative Routing

Implementation of the **Ra-DRL** framework from [*Risk-Aware Energy-Constrained UAV-UGV Cooperative Routing Using Attention-Guided Reinforcement Learning*](https://doi.org/10.1109/ICRA55743.2025.11128262) (ICRA 2025). The system trains a transformer-based deep reinforcement learning policy to jointly optimize UAV–UGV routes and recharging rendezvous, minimizing mission time while keeping mid-mission fuel depletion risk below a configurable threshold.

---

## Repository Structure

| File | Description |
|---|---|
| `run.py` | Main entry point — loads config, selects device, launches training |
| `train_modified.py` | Training loop (REINFORCE + Lagrangian risk penalty, greedy baseline rollouts) |
| `options.py` | All hyperparameters: embedding dim, attention heads, layers, learning rate, batch size, problem size, output paths |
| `eval_modified.py` | Evaluation with greedy or sampling decoding; saves routes to `Tours_output/` |
| `eval_modified_greedy.py` | Greedy-only evaluation baseline |
| `Custom_environment.py` | UAV-UGV scenario environment (stochastic fuel model, road network, rendezvous logic) |

---

## Usage

### Train
Configure hyperparameters in `options.py`, then:
```bash
python run.py
```
Checkpoints are saved to `outputs/{problem}/{run_name}/`; metrics are logged to TensorBoard.

### Evaluate
```bash
python eval_modified.py          # sampling / greedy decoding
python eval_modified_greedy.py   # nearest-neighbor greedy baseline
```



## Citation
```bibtex
@inproceedings{mondal2025riskaware,
  title     = {Risk-Aware Energy-Constrained {UAV-UGV} Cooperative Routing Using Attention-Guided Reinforcement Learning},
  author    = {Mondal, Md Safwan and Ramasamy, Subramanian and Rownak, Ragib and Russo, Luca and Humann, James D. and Dotterweich, James M. and Bhounsule, Pranav},
  booktitle = {2025 IEEE International Conference on Robotics and Automation (ICRA)},
  pages     = {13000--13006},
  year      = {2025}
}
```