import random

from gym import Env
from stable_baselines3 import PPO

from CybORG import CybORG
from CybORG.Agents import B_lineAgent, RedMeanderAgent
from CybORG.Agents.Wrappers import ChallengeWrapper

MAX_STEPS = 100
TOTAL_TIMESTEPS = 1000

SCENARIO_PATH = '../../Shared/Scenarios/Scenario2.yaml'
MODEL_PATH = '../../Evaluation/models/ppo_mixed'

RED_POOL = [B_lineAgent, RedMeanderAgent]


class MixedRedEnv(Env):
    """Wraps CybORG and resamples the Red agent class each reset."""

    def __init__(self, scenario_path, red_pool, max_steps):
        self.scenario_path = scenario_path
        self.red_pool = red_pool
        self.max_steps = max_steps
        self._build()
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

    def _build(self):
        red = random.choice(self.red_pool)
        cyborg = CybORG(self.scenario_path, 'sim', agents={'Red': red})
        self.env = ChallengeWrapper(env=cyborg, agent_name='Blue', max_steps=self.max_steps)

    def reset(self):
        self._build()
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)


def main():
    env = MixedRedEnv(SCENARIO_PATH, RED_POOL, MAX_STEPS)

    model = PPO('MlpPolicy', env, verbose=1)
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save(MODEL_PATH)

if __name__ == '__main__':
    main()
