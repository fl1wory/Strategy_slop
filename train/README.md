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

## `slop_train` — навчання (PPO + self-play)

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU (Blackwell потребує cu128+)
cd train
# 1. Теплий старт: імітація евристичного бота
../.venv/bin/python -m slop_train.bc --episodes 12 --epochs 4 --out ../runs/bc
# 2. PPO із self-play від BC-ваг
../.venv/bin/python -m slop_train.ppo --config configs/ppo_default.json --run ../runs/ppo1 --init ../runs/bc/policy.pt
#    продовження: --resume ../runs/ppo1/checkpoints/latest
# 3. Оцінка проти бота (обидві сторони по черзі)
../.venv/bin/python -m slop_train.evaluate --weights ../runs/ppo1/checkpoints/latest/policy_step<N>.pt --opponent heuristic --games 10
```

- **Політика** (`model.py`): одна дія за крок рішення, факторизована як тип → параметр → тайл; кожна
  голова маскується відповідним блоком маски, тож відхилених дій немає. Енкодер — згорткова піраміда
  128→16 + MLP щільного вектора; тайл — U-Net декодер, FiLM-обумовлений обраними типом і параметром.
- **Суперники** (`rollout.py`): зважений пул `heuristic` / `random` / `idle` / `policy` (знімки політики);
  сторона навчуваного агента випадкова (егоцентричні спостереження роблять це безкоштовним).
- **Нагорода**: ±1 за результат матчу + `score_shaping` × приріст різниці матеріального рахунку (на 1000 балів).
- **Чекпойнти** (`checkpoint.py`): `checkpoint.json` і метадані моделі за схемами `data/schemas/`,
  SHA-256 специфікацій спостережень/дій (`docs/07` §5.1), стан PCG32, оптимізатора та RNG torch;
  `--resume` відновлює навчання точно. Ваги — `state_dict` torch (див. обмеження в `checkpoint.py`).
- Метрики кожної ітерації — `runs/<run>/metrics.jsonl` (швидкість, частка перемог по суперниках, втрати, KL).

### Стабілізація PPO та тривалі запуски

- `value_warmup` — перші ітерації вчиться лише голова цінності (політика заморожена);
  `teacher_kl` / `teacher_kl_decay` — KL(вчитель ‖ політика) до `--init`-ваг, що лінійно згасає;
  `micro_batch` — накопичення градієнта, щоб мінібатч 128 уміщався у 8 ГБ. Конфіг: `configs/ppo_anchor.json`.
- `tools/train/run_chain.sh <run> <config> <init|-> <iterations> [resume]` — запуск без нагляду:
  навчання, потім оцінка проти heuristic/random/idle. Етапи — `<run>.status`, лог — `<run>.log`,
  результати — `<run>/eval_<opp>.txt`.

### Друга машина (Windows + WSL2)

1. PowerShell від адміністратора: `wsl --install -d Ubuntu-24.04`, перезавантаження, створити користувача.
2. Драйвер NVIDIA ставиться лише у Windows (CUDA у WSL береться з нього); у Ubuntu перевірка — `nvidia-smi`.
3. У терміналі Ubuntu (репозиторій — у домашній теці Linux, не на `/mnt/c`, інакше збірка й навчання повільні):
   ```bash
   git clone -b c-api-observations https://github.com/fl1wory/Strategy_slop.git ~/slop && cd ~/slop
   bash tools/train/setup_wsl.sh
   tools/train/exp_b.sh          # експеримент B у фоні; прогрес: tail -f runs/ppo_b.status
   ```
4. Експеримент B: сильніший BC-вчитель (48 ігор, 12 епох, ~5 ГБ RAM) + PPO з більшою часткою
   матчів проти бота (`configs/ppo_heur.json`). Результати — `runs/ppo_b/eval_*.txt`.
