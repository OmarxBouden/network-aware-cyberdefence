import sys

import numpy as np
import matplotlib.pyplot as plt

NAME = sys.argv[1] if len(sys.argv) > 1 else 'ppo_bline'

NPZ_PATH = f'./sweeps/{NAME}/evaluations.npz'
OUT_PATH = f'./plots/learning_curve_{NAME}.png'

data = np.load(NPZ_PATH)
timesteps = data['timesteps']
results = data['results']
mean = results.mean(axis=1)
std = results.std(axis=1)

plt.figure(figsize=(8, 5))
plt.plot(timesteps, mean, label='mean eval reward')
plt.fill_between(timesteps, mean - std, mean + std, alpha=0.2, label='±1 std')
plt.xlabel('Training timesteps')
plt.ylabel('Eval episode reward (100-step)')
plt.title(f'Learning curve — {NAME}')
plt.grid(True)
plt.legend()
plt.savefig(OUT_PATH, dpi=150, bbox_inches='tight')
print(f'Saved {OUT_PATH}')
