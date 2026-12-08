# UAV Reinforcement Learning Hover & Altitude Control

A lightweight, pure-Python (**NumPy + Matplotlib**) **Reinforcement Learning** environment and **REINFORCE Policy Gradient** agent for quadrotor altitude stabilization.

---

## 1. Module & I/O Specification

| Module | File | Method / Formulation | Inputs (`in`) | Outputs (`out`) |
| :--- | :--- | :--- | :--- | :--- |
| **Hover Env** | `uav_rl/env.py` | 1D quadrotor vertical dynamics + quadratic cost | Action $a \in [-1, 1]$ | `obs` $[z_{\text{err}}, v_z]^T$, `reward`, `done` |
| **RL Agent** | `uav_rl/agent.py` | Gaussian policy $\pi(a\mid s)=\mathcal{N}(w^T s, \sigma^2)$ | `obs`, `actions`, `rewards` | Action $a$, episode return $R$ |
| **Training** | `scripts/train_rl_hover.py` | Episodic REINFORCE + return normalization | Episodes ($120$) | Weights $w$, learning curve plot |
| **Unit Tests** | `tests/test_uav_rl.py` | Env API & return improvement check | — | `unittest` pass/fail (`2/2` OK) |

---

## 2. Key Parameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| $m, g, z_{\text{target}}$ | $1.2\text{ kg}, 9.81\text{ m/s}^2, 2.0\text{ m}$ | Mass, gravity, target hover altitude |
| $\gamma, \text{lr}, \sigma$ | $0.98, 0.02, 0.30$ | Discount factor, learning rate, exploration std |
| Reward Function | $-(2 z_{\text{err}}^2 + 0.2 v_z^2 + 0.05 a^2)$ | Altitude, velocity, and effort penalty |

---

## 3. Run & Test Commands

```bash
pip install -r requirements.txt
python scripts/train_rl_hover.py
python -m unittest discover -s tests -v
```

## License
MIT License — **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam)).
