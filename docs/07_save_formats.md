# 07. Формати збереження та серіалізації (Save Formats & Serialization)

Цей документ визначає стандарти бінарного та текстового збереження нейромережевих моделей, евристичних конфігурацій агентів, тренувальних чекпойнтів та реплеїв матчів, а також суворі протоколи валідації сумісності.

---

## 1. Специфікація нейромережевої моделі (Neural Network Model)

Нейромережева модель зберігається у вигляді пари пов'язаних файлів:
1. **Бінарний файл ваг (`.bin`)**: компактний, оптимізований для швидкого відображення в пам'ять (mmap / direct read) вектор тензорів ваг.
2. **Файл метаданих (`.json`)**: людиночитабельний маніфест із даними про тренування, топологію та хешами сумісності.

### 1.1. Структура бінарного файлу ваг (`.bin`)

Бінарний потік має фіксований заголовок розміром 32 байти із наступним упакуванням:

| Зсув (байти) | Тип поля | Назва поля | Значення / Опис |
| :--- | :--- | :--- | :--- |
| `0x00 .. 0x07` | `char[8]` | `magic_bytes` | `SLOPNN01` (`0x53, 0x4C, 0x4F, 0x50, 0x4E, 0x4E, 0x30, 0x31`) |
| `0x08 .. 0x0B` | `uint32_t` | `format_version` | Версія бінарного формату (наразі `1`) |
| `0x0C` | `uint8_t` | `endianness` | `0x01` = Little-Endian (стандарт x86_64 / ARM64) |
| `0x0D` | `uint8_t` | `activation_type` | `1` = ReLU, `2` = GELU, `3` = Tanh, `4` = SiLU |
| `0x0E .. 0x0F` | `uint8_t[2]` | `reserved_padding` | Вирівнювання (нулі) |
| `0x10 .. 0x13` | `uint32_t` | `num_layers` | Кількість шарів у топології (наприклад, $4$) |
| `0x14 .. 0x17` | `uint32_t` | `total_weights_count` | Загальна кількість елементів типу `float32` |
| `0x18 .. 0x1F` | `uint64_t` | `payload_xxh64` | Хеш цілісності корисного навантаження (xxHash64) |
| `0x20 .. end` | `uint32_t[]` | `layer_dimensions` | Масив розмірів шарів довжиною `num_layers + 1` |
| `...` | `float32[]` | `weights_and_biases`| Сирі ваги шарів ($W_0, b_0, W_1, b_1, \dots$) у форматі IEEE 754 |

### 1.2. Супровідний файл метаданих (`model_metadata.json`)
Супровідний JSON-файл валідується схемою [data/schemas/model_metadata.schema.json](file:///run/media/fl1wory/106C782F6C781228/Projects/C++/slop/data/schemas/model_metadata.schema.json).

```json
{
  "model_name": "agent_alpha_v1",
  "format_version": 1,
  "binary_file": "agent_alpha_v1.bin",
  "obs_spec_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "act_spec_hash": "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
  "architecture": {
    "type": "mlp",
    "input_size": 256,
    "output_size": 64,
    "hidden_layers": [512, 256, 128],
    "activation": "relu"
  },
  "training_stats": {
    "total_steps": 5000000,
    "total_episodes": 12500,
    "win_rate": 0.684,
    "elo_rating": 1642.5
  },
  "metadata": {
    "created_at": "2026-11-12T12:00:00Z",
    "seed": 42,
    "git_commit": "a1b2c3d4e5f67890",
    "author_or_run_id": "ppo_experiment_run_04"
  }
}
```

---

## 2. Структура класичного евристичного блоку рішень

Для бейзлайн-ботів та scripted-агентів використовується конфігурація у форматі JSON (валідується [data/schemas/heuristic_agent_config.schema.json](file:///run/media/fl1wory/106C782F6C781228/Projects/C++/slop/data/schemas/heuristic_agent_config.schema.json)).

```json
{
  "agent_name": "rule_based_turtle_v1",
  "version": "1.0.0",
  "economic_thresholds": {
    "min_drills_per_ore_patch": 2,
    "reserve_iron_plates_for_defense": 40,
    "reserve_ammo_packs_before_attack": 50,
    "factory_expansion_trigger_plates": 60
  },
  "utility_weights": {
    "weight_economy_expansion": 1.25,
    "weight_base_defense": 2.0,
    "weight_army_production": 1.5,
    "weight_attack_enemy_core": 0.8
  },
  "behavior_tree_params": {
    "army_attack_threshold_units": 15,
    "army_retreat_health_ratio": 0.35,
    "scout_to_tank_ratio": 2.0,
    "turret_density_radius": 10.0
  }
}
```

### 2.1. Реалізація (`ai/heuristic_agent.*`, конфіг за замовчуванням `data/agents/heuristic_default.json`)
Бот читає світ (повна видимість, Q-002), але діє лише звичайними егоцентричними наказами, перевіреними маскою, — як і нейромережа, тому одна логіка грає за обидві сторони. Тлумачення полів:

| Поле | Як використовується |
| :--- | :--- |
| `min_drills_per_ore_patch` | Мінімум ліній «фабрика + бур» на тип руди (базова + розширення). Одна фабрика переробляє лише одну лінію руди, тож економіка росте парами фабрика+бур. |
| `reserve_iron_plates_for_defense` | Пластини, які армія не може витрачати, доки оборона не завершена. |
| `reserve_ammo_packs_before_attack` | Мінімум боєприпасів у турелях (не більше їхньої ємності), перш ніж армія вийде з бази. |
| `factory_expansion_trigger_plates` | Після досягнення мінімуму нові пари фабрика+бур будуються, коли в ядрі ≥ цієї кількості пластин. |
| `weight_*` | Утилітарний порядок цілей на кожному кроці: оборона, армія, розширення економіки (×2, поки нижче мінімуму). |
| `weight_attack_enemy_core` | Масштабує поріг атаки: ефективний поріг = ⌈`army_attack_threshold_units` / вага⌉ (типово ⌈15/0.8⌉ = 19). |
| `army_retreat_health_ratio` | Відступ, коли сумарне HP армії падає нижче цієї частки (або чисельність < половини порогу). |
| `scout_to_tank_ratio` | Танк замовляється, коли розвідників ≥ ratio × (танки + 1) і він доступний за ресурсами. |
| `turret_density_radius` | Турелі ставляться лише в слотах біля фабрики боєприпасів у межах цього радіуса від ядра; кількість = round(`weight_base_defense`), не більше слотів. |

Типовий бот знищує ядро бездіяльного або випадкового суперника приблизно на 12 100-му тіку (≈ 6.7 хв), не отримавши жодної відхиленої команди.

---

## 3. Тренувальний чекпойнт (Training Checkpoint)

Чекпойнт фіксує повний стан навчання для можливості відновлення сесії без найменшого зсуву в гіперпараметрах або PRNG.
Валідується схемою [data/schemas/training_checkpoint.schema.json](file:///run/media/fl1wory/106C782F6C781228/Projects/C++/slop/data/schemas/training_checkpoint.schema.json).

```json
{
  "checkpoint_version": 1,
  "created_at": "2026-11-12T12:15:00Z",
  "iteration_counters": {
    "epoch": 45,
    "generation": 180,
    "global_step": 3600000,
    "total_episodes": 9000
  },
  "prng_state": {
    "algorithm": "pcg32",
    "state_hex": "0x853c49e6748fea9b",
    "inc_hex": "0xda3e39cb94b95bdb"
  },
  "optimizer_state": {
    "type": "adam",
    "learning_rate": 0.0003,
    "weight_decay": 0.0001,
    "state_binary_file": "optimizer_momentum_step_3600000.bin"
  },
  "models_manifest": [
    {
      "model_id": "elite_candidate_01",
      "metadata_file": "candidate_01_meta.json",
      "binary_weights_file": "candidate_01_weights.bin",
      "fitness_score": 1845.2
    }
  ]
}
```

---

## 4. Запис повтору матчу (Match Replay)

Файл реплею (`.replay.json` або бінарний контейнер) фіксує лише вхідні умови та команди кожного тіка, що дозволяє відтворити матч тривалістю 10 хвилин у файлі розміром у кілька сотень кілобайт.
Валідується схемою [data/schemas/match_replay.schema.json](file:///run/media/fl1wory/106C782F6C781228/Projects/C++/slop/data/schemas/match_replay.schema.json).

```json
{
  "replay_version": 1,
  "match_header": {
    "seed": 133742,
    "ticks_per_second": 30,
    "map_gen_hash": "b4c8...67a1",
    "rules_spec_hash": "9f21...33d2",
    "player_1": {
      "id": 1,
      "name": "NeuralNet_Alpha",
      "agent_type": "reinforcement_learning"
    },
    "player_2": {
      "id": 2,
      "name": "Heuristic_Turtle",
      "agent_type": "behavior_tree"
    }
  },
  "command_log": [
    {
      "tick": 0,
      "player_id": 1,
      "commands": [
        { "command_type": "build", "building_type": "drill", "tile_x": 18, "tile_y": 14 }
      ]
    },
    {
      "tick": 45,
      "player_id": 1,
      "commands": [
        { "command_type": "build_conveyor", "tile_x": 18, "tile_y": 16, "direction": "dir_down" }
      ]
    }
  ],
  "state_checkpoints": [
    { "tick": 0, "state_hash_xxh64": "A1B2C3D4E5F60001" },
    { "tick": 100, "state_hash_xxh64": "98F231D5E91100C4" },
    { "tick": 200, "state_hash_xxh64": "44BC201AA943D8F2" }
  ],
  "match_outcome": {
    "winner_player_id": 1,
    "finish_tick": 4820,
    "reason": "core_destroyed",
    "final_scores": {
      "player_1_score": 1420.0,
      "player_2_score": 680.0
    }
  }
}
```

### 4.1. Контрольні хеші стану (State Checkpoints)
- Кожні 100 тіків (`replay_checkpoint_interval_ticks` = 100 [TUNABLE]) записується 64-бітний контрольний хеш стану гри (xxHash64 повного упакованого бінарного образу симуляції).
- Під час відтворення реплею симуляція на відповідному тіку порівнює свій локальний хеш із хешем із реплею. Якщо хеші не збігаються, негайно фіксується розсинхронізація (desync).

### 4.2. Реалізація (`sim/replay.*`, `tools/slop_replay`)
- **Конвенція тіків**: запис `command_log` з `tick = T` застосовується кроком, що починається при `current_tick() == T` (перший крок матчу — `T = 0`). Контрольна точка з `tick = T` — хеш стану, коли `current_tick() == T` (точка `0` — початковий стан). Остання контрольна точка завжди на тіку завершення.
- **Хеш стану**: xxHash64 канонічного little-endian образу (`Simulation::serialize_state`, версія `kStateFormatVersion`), що містить тік, PRNG, карту, будівлі з інвентарями, конвеєри, юніти, точки збору, черги заводів, турелі, щити, результат матчу та снаряди.
- **`map_gen_hash`** — хеш тайлів згенерованої карти; **`rules_spec_hash`** — xxHash64 вмісту всіх завантажених `data/*.json` (`GameConfig::rules_hash`). Реплей з іншими правилами або картою відхиляється до симуляції.
- **Команди** записуються вже декодованими, у світових координатах і з полями з `docs/06` §5.1 (`tile_x/tile_y`, `building_tile_x/y`, `factory_tile_x/y`, `target_tile_x/y`, `direction` як `dir_*`). Записуються всі подані команди, включно з відхиленими — відхилення теж детерміноване.
- **Незавершений матч** зберігається з `match_outcome.unfinished = true`; перевірка тоді йде до останньої контрольної точки.
- **Перевірка**: `slop_replay verify <file> [--data <dir>]` (коди виходу 0 / 1 / 2), C-API `slop_replay_verify`, Python `slop_env.verify_replay`. Повідомляється перший тік розбіжності з очікуваним і фактичним хешем.
- **Розмір**: повний 10-хвилинний матч двох випадкових агентів ≈ 210 КіБ.

---

## 5. Правила сумісності та обробки помилок (Compatibility Protocol)

Для уникнення "мовчазних падінь", невизначеної поведінки (UB) та некоректних результатів застосовуються суворі правила перевірки файлів перед завантаженням:

### 5.1. Порядок валідації моделі нейромережі
1. **Перевірка магічного числа**: перші 8 байтів бінарного файлу повинні строго дорівнювати ASCII-рядку `SLOPNN01`. Якщо ні — негайна відмова: `ERR_INVALID_MAGIC_HEADER`.
2. **Перевірка версії формату**: поле `format_version` повинно збігатися з поточною версією рушія інференсу. У разі невідповідності мажорної версії — `ERR_UNSUPPORTED_FORMAT_VERSION`.
3. **Перевірка хешу специфікації спостережень (`obs_spec_hash`)**:
   - Обчислюється SHA-256 від структури вектора спостереження `ObservationSpec`.
   - Якщо хеш у метаданих моделі не збігається з поточним хешем симуляції, модель не може коректно сприймати світ (змінився розмір або значення ознак). Модель **не завантажується**: `ERR_OBSERVATION_SPEC_MISMATCH`.
4. **Перевірка хешу простору дій (`act_spec_hash`)**:
   - Обчислюється SHA-256 від структури дій `ActionSpec`.
   - У разі розбіжності модель **не завантажується**: `ERR_ACTION_SPEC_MISMATCH`.
5. **Контрольна сума ваг**: обчислюється `xxh64` від масиву ваг і зіставляється з `payload_xxh64` у заголовку. Якщо пошкоджено хоча б 1 біт — `ERR_CORRUPTED_WEIGHTS_PAYLOAD`.

### 5.2. Поведінка системи при виявленні несумісності
- Жоден несумісний файл не допускається до виконання.
- Програма не падає з segmentation fault, а повертає структурований статус помилки із детальним текстовим повідомленням у журнал.
- У навчальному конвеєрі агент із пошкодженим чекпойнтом дискваліфікується або перезавантажується з останнього валідного чекпойнта.

