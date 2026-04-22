from stable_baselines3 import PPO

from CybORG import CybORG
from CybORG.Agents import RedMeanderAgent
from CybORG.Agents.Wrappers import ChallengeWrapper

MAX_STEPS = 100
TOTAL_TIMESTEPS = 1000

SCENARIO_PATH = '../../Shared/Scenarios/Scenario2.yaml'
MODEL_PATH = '../../Evaluation/models/ppo_meander'


def main():
    cyborg = CybORG(SCENARIO_PATH, 'sim', agents={'Red': RedMeanderAgent})
    env = ChallengeWrapper(env=cyborg, agent_name='Blue', max_steps=MAX_STEPS)

    model = PPO('MlpPolicy', env, verbose=1)
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save(MODEL_PATH)

if __name__ == '__main__':
    main()
