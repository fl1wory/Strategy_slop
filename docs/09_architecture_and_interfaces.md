# 09. Архітектура C++ ядра та інтерфейси штучного інтелекту (Architecture & AI Interfaces)

Цей документ визначає технічну архітектуру ядра симуляції на C++20, організацію пам'яті за принципами Data-Oriented Design (DOD), точну структуру гібридного простору спостережень (Observation Space), маскування дій (Action Masking) та низькорівневий C-API для інтеграції з Python/PyTorch.

---

## 1. Архітектура пам'яті ядра: Data-Oriented Design (DOD)

Згідно з погодженим рішенням `Q-006`, рушій не використовує зовнішніх важких ECS-фреймворків чи ООП-ієрархій із віртуальними методами. Вся пам'ять організована у суміжних плоских пулах компонентів (`contiguous DOD pools`), що гарантує кеш-локальність (L1/L2 cache-friendly), відсутність динамічних алокацій під час кроку тіка та абсолютний детермінізм.

```text
+--------------------------------------------------------------------------+
|                            SimulationContext                             |
+--------------------------------------------------------------------------+
  |-- TerrainGrid (128x128 масив uint8_t tile_types)
  |-- BuildingPool:
  |     ├── dense_entity_id:   std::vector<uint32_t>
  |     ├── transform:         std::vector<TileTransform> (x, y, w, h)
  |     ├── health:            std::vector<HealthComponent> (current, max)
  |     ├── buffers:           std::vector<InventoryBuffer> (input, output)
  |     └── state:             std::vector<BuildingSpecificState>
  |-- UnitPool:
  |     ├── dense_entity_id:   std::vector<uint32_t>
  |     ├── position:          FixedVec2 (pixel_x, pixel_y; фіксована кома 16.16, див. Q-010)
  |     ├── velocity:          FixedVec2 (px/тік)
  |     ├── combat:            std::vector<UnitCombatComponent>
  |     └── health:            std::vector<HealthComponent>
  |-- ConveyorGrid (128x128 масив ConveyorCell: dir, item_id, progress)
  |-- ProjectilePool (фіксований масив куль/снарядів прямої наводки)
  |-- FlowFieldSystem (дискретне інтеграційне поле навігації)
  └── PRNG (екземпляр pcg32_random_t)
```

### 1.1. Ідентифікація сутностей (SlotMap / Sparse-Dense Pattern)
- Кожна сутність має 32-бітний ідентифікатор `EntityId`:
  - 20 біт: індекс сутності (`index`, максимум 1 048 576 сутностей).
  - 12 біт: покоління (`generation`, для запобігання проблемі ABA при перевикористанні слотів).
- Всі системи симуляції ітерують виключно щільні масиви (`dense vectors`), що виключає стрибки вказівників по пам'яті (pointer chasing) та промахи кешу (cache misses).

### 1.2. Гарантія нульових алокацій у рантаймі
- При запуску матчу всі пули компонентів резервують максимальний розмір пам'яті (`reserve()`) згідно з лімітами із [06_match_rules.md](file:///run/media/fl1wory/106C782F6C781228/Projects/C++/slop/docs/06_match_rules.md) (500 будівель, 50 юнітів, 2000 снарядів/предметів).
- Жоден виклик `malloc`, `free`, `new` або `delete` не здійснюється під час ігрового тіка.

---

## 2. Гібридний простір спостережень (Observation Space)

Згідно з рішенням `Q-007` та повною видимістю карти (`Q-002`), стан гри подається агенту у вигляді двох узгоджених тензорів: **просторового 2D-тензора карти** (для згорткових/spatial шарів) та **1D-вектора глобальних метрик** (для повнозв'язних шарів).

### 2.1. Просторовий тензор карти (`spatial_observation_tensor`)
- **Розмірність**: $C \times 128 \times 128$ (float32, значення нормалізовані в діапазоні $[0.0, 1.0]$ або $[-1.0, 1.0]$).
- Кількість каналів: $C = 10$ [TUNABLE].

| Канал | Назва каналу | Тип значень | Опис |
| :--- | :--- | :--- | :--- |
| **0** | `terrain_channel` | 0.0 або 1.0 | 1.0 = скеля/непрохідна перешкода (`rock_obstacle`), 0.0 = земля (`floor`) |
| **1** | `ore_iron_channel` | 0.0 .. 1.0 | 1.0 = тайл родовища заліза (`ore_iron`), 0.0 = інше |
| **2** | `ore_copper_channel`| 0.0 .. 1.0 | 1.0 = тайл родовища міді (`ore_copper`), 0.0 = інше |
| **3** | `friendly_buildings`| 0.0 .. 1.0 | Покриття тайлів власними будівлями (нормалізоване значення HP: $\text{cur\_hp} / \text{max\_hp}$) |
| **4** | `enemy_buildings` | 0.0 .. 1.0 | Покриття тайлів будівлями супротивника (нормалізоване значення HP) |
| **5** | `conveyor_flow_x` | -1.0 .. 1.0 | Горизонтальний вектор напрямку власних конвеєрів (-1 = вліво, +1 = вправо) |
| **6** | `conveyor_flow_y` | -1.0 .. 1.0 | Вертикальний вектор напрямку власних конвеєрів (-1 = вгору, +1 = вниз) |
| **7** | `friendly_units` | 0.0 .. 1.0 | Щільність та наявність власних юнітів (розвідники = 0.5, важкі танки = 1.0) |
| **8** | `enemy_units` | 0.0 .. 1.0 | Щільність та наявність ворожих юнітів |
| **9** | `shield_coverage` | 0.0 .. 1.0 | Зона дії активних захисних куполів щитів (власні = +1.0, ворожі = -1.0) |

### 2.2. Щільний 1D вектор гравця (`dense_feature_vector`)
- **Розмірність**: 64 елементи (`float32`) [TUNABLE].
- Містить скалярні глобальні показники:
  - `[0]`: нормалізований прогрес матчу ($\text{tick} / \text{max\_match\_ticks}$).
  - `[1]`: власне здоров'я ядра ($\text{core\_hp} / 10000.0\text{f}$).
  - `[2]`: здоров'я ядра ворога ($\text{enemy\_core\_hp} / 10000.0\text{f}$).
  - `[3 .. 6]`: ресурси у власному ядрі (`iron_plate`, `copper_wire`, `ammo_pack`, `circuit`, нормалізовані через `/1000.0f`).
  - `[7 .. 10]`: оцінка темпу приросту ресурсів за останні 5 секунд (швидкість економіки).
  - `[11]`: поточна кількість юнітів ($\text{units\_count} / \text{max\_unit\_cap}$).
  - `[12]`: поточний ліміт армії ($\text{unit\_cap} / 50.0\text{f}$).
  - `[13 .. 20]`: кількість діючих будівель кожного типу (`drill`, `factory`, `turret`, `wall`, `shield` тощо).
  - `[21 .. 63]`: зарезервовано для додаткових показників ефективності (витрата патронів, відбиті атаки).

---

## 3. Простір дій та маскування (Action Space & Masking)

### 3.1. Структура кроку дій агента
Агент приймає рішення раз на 15 тіків (`action_interval_ticks` = 15 [TUNABLE], двічі на секунду). На кожному кроці агент може видати пакет із максимум $K = 4$ наказів [TUNABLE].

Кожен наказ кодується дискретним набором параметрів:
$$\text{Action} = \{\text{action\_type}, \text{tile\_x}, \text{tile\_y}, \text{param}\}$$
- `action_type`:
  - `0`: `ACTION_NOOP` (пропуск наказу).
  - `1`: `ACTION_BUILD` (будівництво споруди; `param` кодує `building_type_id`).
  - `2`: `ACTION_BUILD_CONVEYOR` (будівництво конвеєра; `param` кодує напрямок: $0=\text{up}, 1=\text{right}, 2=\text{down}, 3=\text{left}$).
  - `3`: `ACTION_DEMOLISH` (знесення власної будівлі).
  - `4`: `ACTION_SET_RECIPE` (призначення рецепта на заводі; `param` кодує `recipe_id`).
  - `5`: `ACTION_PRODUCE_UNIT` (замовлення юніта на заводі; `param` кодує `unit_type_id`).
  - `6`: `ACTION_SET_RALLY` (встановлення точки збору/штурму армії).

### 3.2. Маскування недійсних дій (Action Masking)
Для запобігання неефективному навчанню (коли агент намагається будувати на скелях чи без ресурсів) симуляція генерує бінарну маску валідності:
- Розмір маски: масив бітів або булевих значень, що відповідають кожному можливому вибору.
- Якщо у ядра недостатньо `iron_plate` для зведення `drill`, варіант `ACTION_BUILD(drill)` маскується нулем (`0`).
- Якщо тайл $(x, y)$ зайнятий перешкодою чи будівлею, будівництво на ньому маскується нулем.
- Алгоритми PPO / MaskablePPO множать логити нейромережі на маску, унеможливлюючи вибір недопустимих дій.

---

## 4. Специфікація C-API (`extern "C"`) та Python-обгортки

Згідно з рішенням `Q-008`, ядро компілюється як спільна бібліотека (`libslop_core.so`), що надає чистий C-інтерфейс без оверхеду віртуальних машин.

### 4.1. Сигнатури функцій C-API (`include/slop_c_api.h`)

```c
#ifndef SLOP_C_API_H
#define SLOP_C_API_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Непрозорий вказівник на екземпляр симуляції
typedef struct SlopSimulation SlopSimulation;

// Структура окремої команди
typedef struct {
    uint8_t action_type;
    uint8_t tile_x;
    uint8_t tile_y;
    uint8_t param;
} SlopAction;

// Створення та знищення сесії симуляції
SlopSimulation* slop_sim_create(uint64_t seed);
void slop_sim_destroy(SlopSimulation* sim);
void slop_sim_reset(SlopSimulation* sim, uint64_t new_seed);

// Виконання одного макрокроку симуляції (15 тіків)
// Повертає true, якщо симуляція триває, false, якщо матч завершився
bool slop_sim_step(
    SlopSimulation* sim,
    const SlopAction* p1_actions, uint32_t p1_count,
    const SlopAction* p2_actions, uint32_t p2_count
);

// Отримання спостереження для конкретного гравця (player_id = 1 або 2)
// out_spatial_tensor: вказівник на масив розміру (10 * 128 * 128) float32
// out_dense_vector: вказівник на масив розміру 64 float32
void slop_sim_get_observation(
    const SlopSimulation* sim,
    int32_t player_id,
    float* out_spatial_tensor,
    float* out_dense_vector
);

// Отримання стану завершення матчу
// out_winner: 0 = нічия/триває, 1 = P1, 2 = P2
// out_reason: числовий код MatchEndReason (sim/match.hpp): 0 none, 1 core_destroyed,
//             2 mutual_destruction, 3 timeout_core_hp, 4 timeout_score, 5 draw, 6 disqualification
void slop_sim_get_result(
    const SlopSimulation* sim,
    int32_t* out_winner,
    int32_t* out_reason,
    float* out_p1_score,
    float* out_p2_score
);

#ifdef __cplusplus
}
#endif

#endif // SLOP_C_API_H
```

### 4.2. Інтеграція з Python (Gymnasium / PettingZoo)
Через `pybind11` створюється модуль `slop_env`, який реалізує інтерфейс `ParallelEnv` бібліотеки PettingZoo:
- `obs, rewards, terminations, truncations, infos = env.step(actions)`
- Тензори повертаються як zero-copy `numpy.ndarray` (відображення пам'яті C++ буферів без зайвого копіювання).
- Дозволяє розгортати паралельні середовища (`SubprocVecEnv` або `AsyncVectorEnv`) для тренування агентів у тисячі потоків зі швидкістю понад 100 000 ігрових тіків за секунду на сучасному багатоядерному процесорі.

---

## 5. Стан реалізації та відхилення від специфікації вище

Розділи 2–4 описують початковий задум. Фактичний інтерфейс (`ai/`, `train/slop_env/`) відрізняється так:

### 5.1. Система координат
Спостереження, маски та координати дій **егоцентричні** (Q-020): для `player_2` карта повернута на 180°, тож кожен агент бачить своє ядро у лівому верхньому куті, а напрямки конвеєрів теж повертаються. Одна політика може грати за обидві сторони.

### 5.2. Просторовий тензор
$C = 10 + N_{\text{building\_types}}$ (зараз 19). Канали 0–9 — як у таблиці §2.1; канали $10 + b$ — по одному на тип будівлі (`BuildingTypeId` $b$): $+\text{hp}/\text{max\_hp}$ для своїх, $-\text{hp}/\text{max\_hp}$ для ворожих. Канали юнітів 7–8 — сума `observation_weight` юнітів на тайлі (з `units.json`, розвідник 0.5, танк 1.0), обрізана до 1.

### 5.3. Щільний вектор (64 float32)
| Індекси | Зміст |
| :--- | :--- |
| 0 | `tick / max_match_ticks` |
| 1, 2 | HP власного / ворожого ядра (частка) |
| 3 … 3+I−1 | запаси ядра по кожному предмету (`items.json`, I = 6), `/1000` |
| далі I | чиста зміна запасів ядра за останні 150 тіків, `/100` |
| далі 4 | `units / cap`, `cap / 50`, `own_units / 50`, `enemy_units / 50` |
| далі B, B | кількість власних / ворожих будівель кожного типу, `/50` |
| далі 3 | власний рахунок `/10000`, ворожий рахунок `/10000`, частка відхилених наказів минулого кроку |
| решта | 0 (резерв) |

### 5.4. Маска дій
Факторизована: один масив `uint8` розміру `mask_size`, блоки за зміщеннями з `SlopSpec`: типи дій `[7]`, будівництво `[B][H][W]` (валідні лівоверхні кути футпринта з урахуванням ресурсів, скель, будівель, юнітів, руди для бура), конвеєри `[H][W]`, знесення `[H][W]`, рецепти — тайли `[H][W]` + параметр `[R]`, юніти — тайли `[H][W]` + параметр `[U]`, точка збору `[H][W]`. Маска консервативна: усе, що вона дозволяє, буде прийнято симуляцією (перевірено тестом випадкової гри).

### 5.5. C-API
Фактичний заголовок — `ai/include/slop_c_api.h`. Відмінності від §4.1: `slop_sim_create(const char* data_dir, uint64_t seed)`; додано `slop_sim_get_spec`, `slop_sim_get_action_mask`, `slop_sim_get_step_info`, `slop_sim_get_score_milli`, `slop_sim_current_tick`, `slop_sim_state_hash`, `slop_last_error` та функції імен типів. Бібліотека експортує лише символи `SLOP_API`.

### 5.6. Python
Замість pybind11 — `ctypes` (`train/slop_env/`), без компіляції адаптера; накладні витрати незначні, бо один виклик покриває 15 тіків. `SlopParallelEnv` реалізує PettingZoo `ParallelEnv`; маска передається під ключем `mask` (не `action_mask`, бо вона не у форматі `action_space.sample(mask=...)`). Нагорода: ±1 / 0 у кінці матчу та опційний зсув `score_shaping · Δ(рахунок − рахунок ворога)`.

