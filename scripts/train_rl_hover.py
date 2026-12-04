"""Train Gaussian Policy Gradient agent on UAVHoverEnv and plot learning curve."""

import os
import sys
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_rl import GaussianPolicyAgent, UAVHoverEnv


def train(episodes: int = 120) -> tuple[list[float], GaussianPolicyAgent]:
    env = UAVHoverEnv(target_z=2.0)
    agent = GaussianPolicyAgent(obs_dim=2, lr=0.02, gamma=0.98, sigma=0.3, seed=42)
    ep_rewards: list[float] = []

    for ep in range(episodes):
        obs = env.reset(seed=ep)
        obs_list, act_list, rew_list = [], [], []
        done = False
        while not done:
            act = agent.act(obs)
            next_obs, rew, done = env.step(act)
            obs_list.append(obs)
            act_list.append(act)
            rew_list.append(rew)
            obs = next_obs
        total_r = agent.update(obs_list, act_list, rew_list)
        ep_rewards.append(total_r)

    return ep_rewards, agent


def main() -> None:
    rewards, agent = train(120)
    print(f"Trained weights: {agent.w}, Final episode return: {rewards[-1]:.2f}")

    plt.figure(figsize=(7, 4))
    plt.plot(rewards, linewidth=1.4)
    plt.xlabel("Episode")
    plt.ylabel("Total Return")
    plt.title("UAV Hover RL Policy Gradient Learning Curve")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
