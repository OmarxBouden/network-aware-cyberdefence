# Network-Aware Defence

Research project on RL-based network defence, built on top of CybORG / CAGE Challenge 2.

## Progress
- Read the CAGE 2 paper *On Autonomous Agents in a Cyber Defence Environment* which is a brief analysis of contest results and submitted approaches.
- Followed the tutorial included in the CAGE 2 repo.
- Explored CybORG and CAGE Challenge 2 (env, wrappers, scenarios, scripted red agents).
- Trained a first PPO agent against `B_lineAgent` (`CybORG/CybORG/Agents/training/ppo_bline.py`); evaluated via `CybORG/CybORG/Evaluation/evaluation.py`.
- Added two more PPO variants to compare opponent-training strategies: `ppo_meander.py` (vs `RedMeanderAgent`) and `ppo_mixed.py` (random B_line/Meander each episode).
- Added a timestep sweep, `ppo_bline_sweep.py`, that periodically evaluates during training to locate the plateau and justify `TOTAL_TIMESTEPS`.
- I will follow up with a visualization of the results from the last two points, on the next push.
- Added `REQUIREMENTS.md` to flag library-version inconsistencies between CybORG (an old codebase) and current Python frameworks. Please update when you see new incompatibilities or inconsistencies, if any.