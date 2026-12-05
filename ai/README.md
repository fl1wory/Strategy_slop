# Штучний інтелект (AI)
Інтерфейси агентів, евристичні алгоритми, модулі прийняття рішень та обгортки для взаємодії ботів із грою.

- `include/ai/agent_env.hpp` — `AgentEnv`: макрокроки, егоцентричні спостереження, декодування дій, маски дій.
- `include/ai/ego_frame.hpp` — перетворення координат гравця 2 (поворот на 180°).
- `include/ai/heuristic_agent.hpp` — `HeuristicAgent`: скриптований суперник і бейзлайн (`docs/07` §2.1), конфіг `data/agents/heuristic_default.json`.
- `include/slop_c_api.h` — C-API спільної бібліотеки `libslop_core.so` (ціль CMake `slop_core`).
