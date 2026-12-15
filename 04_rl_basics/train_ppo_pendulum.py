import os
import gymnasium as gym
from stable_baselines3 import PPO

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs", "ppo_pendulum")
MODELS = os.path.join(HERE, "..", "models")

def train(seed, lr=1e-3, total_timesteps=200_000):
    env = gym.make("Pendulum-v1")                       # make Pendulum-v1
    model = PPO(
        "MlpPolicy", env,
        n_steps=1024, gae_lambda=0.95, gamma=0.9, n_epochs=10,
        learning_rate=lr, use_sde=True, sde_sample_freq=4, clip_range=0.2,
        seed=seed, verbose=1, tensorboard_log=RUNS,
    )
    model.learn(total_timesteps = total_timesteps, tb_log_name=f"lr{lr}_seed{seed}")                          # train for total_timesteps, tb_log_name=f"seed{seed}"
    os.makedirs(MODELS, exist_ok=True)
    model.save(os.path.join(MODELS, f"ppo_pendulum_lr{lr}_seed{seed}"))

if __name__ == "__main__":
    for seed in [0, 1, 2]:
        train(seed, lr = 3e-4)