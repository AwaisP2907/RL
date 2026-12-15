import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")

def evaluate(model_path, n_episodes=20, seed=1000):
    model = PPO.load(model_path)
    env = gym.make("Pendulum-v1")            # separate eval env
    returns = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)  # different start per episode, same across models
        ep_return = 0.0
        done = False
        while not done:
            # YOU:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)
    print(np.round(returns).astype(int))
    return np.mean(returns), np.std(returns)

if __name__ == "__main__":
    for seed in [0, 1, 2]:
        path = os.path.join(MODELS, f"ppo_pendulum_lr0.0003_seed{seed}")
        mean, std = evaluate(path)
        print(f"seed {seed}: return {mean:.1f} ± {std:.1f}")