"""Python access to the Slop simulation core (libslop_core.so).

    from slop_env import SlopParallelEnv
    env = SlopParallelEnv(seed=1)
    obs, infos = env.reset()
"""

from .core import ActionType, EndReason, MatchResult, SlopCore, SlopError, verify_replay
from .parallel_env import SlopParallelEnv, parallel_env

__all__ = [
    "ActionType", "EndReason", "MatchResult", "SlopCore", "SlopError",
    "SlopParallelEnv", "parallel_env", "verify_replay",
]
