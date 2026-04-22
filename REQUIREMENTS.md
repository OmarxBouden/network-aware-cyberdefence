# Requirements

Tested on Python 3.9 (conda env), found people reporting bugs with ulterior versions

## Install
```
pip install -e .          # pulls gym, numpy, pyyaml, paramiko, prettytable, docutils, pytest
pip install stable-baselines3  # for PPO training/eval
pip install matplotlib         # for learning-curve plots
```

## Notes
- **stable-baselines3**: any 2.x is fine (tested on 2.7.1). It detects the legacy `gym.Env` from CybORG and auto-wraps it via `patch_gym.py`, so no need to pin to the old 1.x line. Saw a one-time `UserWarning` about gym → gymnasium, but we can safely ignore it for our use case.
- **gym**: comes from CybORG's setup; do not upgrade to gymnasium manually — CybORG's wrappers still inherit from `gym.Env`.
- **numpy**: 2.x works (tested on 2.0.2). The `gym` package prints "does not support NumPy 2.0" warning on import, but the APIs CybORG actually uses still function. PPO trains end-to-end without error.
