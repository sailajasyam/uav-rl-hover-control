# UAV Reinforcement Learning Hover & Altitude Control

A lightweight, pure-Python (**NumPy + Matplotlib**) **Reinforcement Learning** environment and continuous-action Policy Gradient agent for quadrotor UAV hover stabilization and setpoint tracking.

## Structure

```text
uav-rl-hover-control/
├── uav_rl/
│   ├── __init__.py
│   ├── env.py          # Continuous-control UAV hover & altitude environment
│   └── agent.py        # Gaussian Policy Gradient (REINFORCE + baseline) agent
├── scripts/
│   └── train_rl_hover.py  # Train agent and plot learning curve
├── tests/
│   └── test_uav_rl.py     # Unit tests for environment and training progress
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Getting Started

```bash
pip install -r requirements.txt
python scripts/train_rl_hover.py
python -m unittest discover -s tests -v
```

## Author

- **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam))

## License

MIT License — see [LICENSE](LICENSE).
