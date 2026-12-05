// slop_replay — inspect and verify match replays (docs/07 §4).
//
//   slop_replay verify <replay.json> [--data <dir>]   re-simulate, check checkpoints & outcome
//   slop_replay info   <replay.json> [--data <dir>]   print header, sizes and outcome
//
// Exit codes: 0 ok, 1 verification failed (desync / mismatch), 2 usage or I/O error.
#include "sim/data_loader.hpp"
#include "sim/replay.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#ifndef SLOP_DEFAULT_DATA_DIR
#define SLOP_DEFAULT_DATA_DIR "data"
#endif

namespace {

int usage() {
    std::fprintf(stderr, "usage: slop_replay <verify|info> <replay.json> [--data <dir>]\n");
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string cmd = argv[1];
    const std::string path = argv[2];
    std::string data_dir = SLOP_DEFAULT_DATA_DIR;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else {
            return usage();
        }
    }

    try {
        std::ifstream in(path);
        if (!in) {
            std::fprintf(stderr, "error: cannot open %s\n", path.c_str());
            return 2;
        }
        std::stringstream text;
        text << in.rdbuf();
        const slop::GameConfig config = slop::DataLoader::load_from_directory(data_dir);
        const slop::Replay r = slop::replay_from_json(text.str(), config);

        if (cmd == "info") {
            std::printf("replay v%u  seed %llu  map %s  rules %s%s\n", r.version,
                        static_cast<unsigned long long>(r.seed), slop::hash_to_hex(r.map_gen_hash).c_str(),
                        slop::hash_to_hex(r.rules_spec_hash).c_str(),
                        r.rules_spec_hash == config.rules_hash ? "" : "  (differs from current data!)");
            std::printf("player 1: %s (%s)\nplayer 2: %s (%s)\n", r.player_1.name.c_str(), r.player_1.agent_type.c_str(),
                        r.player_2.name.c_str(), r.player_2.agent_type.c_str());
            size_t n_cmds = 0;
            for (const auto& e : r.command_log) n_cmds += e.commands.size();
            std::printf("commands: %zu in %zu entries, checkpoints: %zu\n", n_cmds, r.command_log.size(), r.checkpoints.size());
            if (r.outcome) {
                std::printf("outcome: %s, winner %u at tick %u\n", slop::to_string(r.outcome->reason),
                            r.outcome->winner_player_id, r.outcome->finish_tick);
            } else {
                std::printf("outcome: (match unfinished)\n");
            }
            return 0;
        }
        if (cmd == "verify") {
            const slop::ReplayVerification v = slop::verify_replay(r, config);
            std::printf("%s %s\n", v.ok ? "OK" : "FAILED", v.message.c_str());
            return v.ok ? 0 : 1;
        }
        return usage();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
