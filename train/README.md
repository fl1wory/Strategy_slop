# Навчання (Training Pipeline)
Інфраструктура навчання з підкріпленням (RL), паралелізація симуляцій та оптимізація ваг моделей.

## `slop_env` — Python-доступ до симуляції
Пакет `slop_env` працює поверх `libslop_core.so` через `ctypes` (див. `docs/09` §5).

```bash
# 1. Зібрати ядро (Release за замовчуванням)
cmake -S . -B build -G Ninja && cmake --build build

# 2. Python-оточення
python3 -m venv .venv
.venv/bin/pip install numpy gymnasium pettingzoo pytest jsonschema xxhash

# 3. Тести
.venv/bin/python -m pytest train/tests
```

```python
import sys; sys.path.insert(0, "train")
from slop_env import SlopParallelEnv
from slop_env.agents import RandomMaskedAgent

env = SlopParallelEnv(seed=1)
obs, infos = env.reset()
bots = {a: RandomMaskedAgent(env.core, seed=i) for i, a in enumerate(env.agents)}
while env.agents:
    obs, rewards, terms, truncs, infos = env.step({a: bots[a].act(obs[a]["mask"]) for a in env.agents})
print(env.core.result())
```

- Бібліотека шукається в `$SLOP_CORE_LIB`, інакше в `build/ai/libslop_core.so`.
- Один `step()` = `action_interval_ticks` (15) тіків симуляції; до `max_actions_per_step` (4) наказів на агента.
- `SlopCore` — низькорівневий доступ: `observe()`, `action_mask()`, `split_mask()`, `result()`, `state_hash()`.
- Суперники: `RandomMaskedAgent` і `HeuristicAgent(env.core, player, config=None)` — скриптований бот
  (економіка, турелі, армія, атака); `reset()` після кожного `env.reset()`.
- Реплеї: `SlopParallelEnv(replay_dir="replays/")` зберігає реплей кожного завершеного матчу
  (`env.last_replay_path`); `slop_env.verify_replay(path)` повторно симулює його і звіряє хеші.
- Для тестів реплеїв потрібні також `xxhash` і `jsonschema` (`.venv/bin/pip install xxhash jsonschema`).
