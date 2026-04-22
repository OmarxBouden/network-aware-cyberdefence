from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from CybORG import CybORG
from CybORG.Agents import B_lineAgent
from CybORG.Agents.Wrappers import ChallengeWrapper

MAX_STEPS = 100
TOTAL_TIMESTEPS = 2_000_000
EVAL_FREQ = 50_000
N_EVAL_EPISODES = 30

SCENARIO_PATH = '../../Shared/Scenarios/Scenario2.yaml'
LOG_DIR = '../../Evaluation/sweeps/ppo_bline'
MODEL_PATH = '../../Evaluation/models/ppo_bline_sweep'


def make_env():
    cyborg = CybORG(SCENARIO_PATH, 'sim', agents={'Red': B_lineAgent})
    return ChallengeWrapper(env=cyborg, agent_name='Blue', max_steps=MAX_STEPS)


def main():
    train_env = make_env()
    eval_env = make_env()

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=LOG_DIR,
        log_path=LOG_DIR,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
    )

    model = PPO('MlpPolicy', train_env, verbose=1)
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=eval_cb)
    model.save(MODEL_PATH)


if __name__ == '__main__':
    main()
