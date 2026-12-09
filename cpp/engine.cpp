// Native C++17 PVS + Quiescence + SOTA NNUE Engine for Tic-Tac-Toe (3x3), Gomoku (15x15), and Xiangqi (9x10).
// Zero external dependencies. Statically linked for portable Windows/Linux shared library loading via ctypes.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#ifdef _WIN32
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#define EXPORT_API extern "C"
#endif

namespace {

constexpr int GAME_TTT = 0;
constexpr int GAME_GOMOKU = 1;
constexpr int GAME_XIANGQI = 2;

constexpr int64_t WIN_SCORE = 1000000000LL;
constexpr int TT_EXACT = 0;
constexpr int TT_LOWER = 1;
constexpr int TT_UPPER = 2;

struct Move {
    int16_t a = 0, b = 0, c = 0, d = 0;
    bool operator==(const Move& o) const {
        return a == o.a && b == o.b && c == o.c && d == o.d;
    }
    bool operator!=(const Move& o) const { return !(*this == o); }
    bool operator<(const Move& o) const {
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        if (c != o.c) return c < o.c;
        return d < o.d;
    }
};

// ---------------- Deterministic Zobrist Tables ----------------
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

struct ZobristTables {
    uint64_t cn_piece[2][225];
    uint64_t cn_turn;
    uint64_t xq_piece[15][90]; // piece + 7 in 0..14
    uint64_t xq_turn;

    ZobristTables() {
        SplitMix64 rng(0xC0FFEE123456789ULL);
        for (int s = 0; s < 2; ++s)
            for (int i = 0; i < 225; ++i)
                cn_piece[s][i] = rng.next();
        cn_turn = rng.next();
        for (int p = 0; p < 15; ++p)
            for (int i = 0; i < 90; ++i)
                xq_piece[p][i] = rng.next();
        xq_turn = rng.next();
    }
};

const ZobristTables ZOB;

// ---------------- NNUE Model ----------------
struct NNUEHead {
    float w2[32 * 512]; // up to h1=256 -> 2*h1=512
    float b2[32];
    float w3[32 * 32];
    float b3[32];
    float w4[32];
    float b4;
};

struct NNUEModel {
    bool loaded = false;
    int num_features = 0;
    int h1 = 0;
    int num_buckets = 0;
    std::vector<float> w1;
    std::vector<float> b1;
    std::vector<NNUEHead> heads;
    std::string loaded_path;
    std::filesystem::file_time_type loaded_mtime{};
    bool has_mtime = false;
};

NNUEModel g_nnue[3];

struct GomokuWindow {
    int cells[5];
    int group_offset;
};

struct CellWinRef {
    int win_id;
    int pos;
};

std::vector<GomokuWindow> g_gomoku_windows;
std::vector<CellWinRef> g_gomoku_cell_windows[225];
constexpr int NNUE_POW3[5] = {1, 3, 9, 27, 81};

void init_gomoku_windows() {
    if (!g_gomoku_windows.empty()) return;
    const int dirs[4][3] = {{0, 1, 0}, {1, 0, 0}, {1, 1, 1}, {1, -1, 1}};
    for (int d = 0; d < 4; ++d) {
        int dr = dirs[d][0], dc = dirs[d][1], is_diag = dirs[d][2];
        for (int r = 0; r < 15; ++r) {
            for (int c = 0; c < 15; ++c) {
                int er = r + 4 * dr, ec = c + 4 * dc;
                if (er < 0 || er >= 15 || ec < 0 || ec >= 15) continue;
                GomokuWindow w{};
                for (int k = 0; k < 5; ++k) w.cells[k] = (r + k * dr) * 15 + (c + k * dc);
                int br = r - dr, bc = c - dc;
                int ar = er + dr, ac = ec + dc;
                bool border = !(br >= 0 && br < 15 && bc >= 0 && bc < 15) ||
                              !(ar >= 0 && ar < 15 && ac >= 0 && ac < 15);
                w.group_offset = (is_diag * 2 + (border ? 1 : 0)) * 243;
                int wid = static_cast<int>(g_gomoku_windows.size());
                g_gomoku_windows.push_back(w);
                for (int k = 0; k < 5; ++k) {
                    g_gomoku_cell_windows[w.cells[k]].push_back({wid, k});
                }
            }
        }
    }
}

inline int xq_find_kb_board(const int8_t* board, int persp) {
    if (persp == 1) {
        const int rs[3] = {9, 8, 7};
        const int cs[3] = {4, 3, 5};
        for (int r : rs)
            for (int c : cs)
                if (board[r * 9 + c] == 1) return (r - 7) * 3 + (c - 3);
        for (int i = 0; i < 90; ++i)
            if (board[i] == 1) return i % 9;
    } else {
        const int rs[3] = {0, 1, 2};
        const int cs[3] = {4, 3, 5};
        for (int r : rs)
            for (int c : cs)
                if (board[r * 9 + c] == -1) return ((9 - r) - 7) * 3 + ((8 - c) - 3);
        for (int i = 0; i < 90; ++i)
            if (board[i] == -1) return (89 - i) % 9;
    }
    return 4;
}

inline int xq_halfka_feat(int kb, int piece, int sq, int persp) {
    int kind = std::abs(piece) - 1;
    int rel = (persp == 1) ? sq : (89 - sq);
    int slot = (piece * persp > 0 ? 0 : 7) + kind;
    return (kb * 14 + slot) * 90 + rel;
}

inline int nnue_phase_bucket_from_count(int game_id, int count) {
    if (game_id == GAME_TTT) return 0;
    if (game_id == GAME_GOMOKU) return count < 16 ? 0 : (count < 48 ? 1 : 2);
    return count > 22 ? 0 : (count > 12 ? 1 : 2);
}

inline float screlu(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return x * x;
}

bool load_nnue_internal(int game_id, const char* path) {
    if (game_id < 0 || game_id > 2 || !path || !path[0]) return false;
    std::error_code ec;
    auto cur_mtime = std::filesystem::last_write_time(path, ec);
    bool cur_has_mtime = !ec;
    if (g_nnue[game_id].loaded && g_nnue[game_id].loaded_path == path &&
        cur_has_mtime && g_nnue[game_id].has_mtime && g_nnue[game_id].loaded_mtime == cur_mtime) {
        return true;
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;

    char magic[4];
    int32_t ver = 0, nf = 0, h1 = 0, nb = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&ver), 4);
    in.read(reinterpret_cast<char*>(&nf), 4);
    in.read(reinterpret_cast<char*>(&h1), 4);
    in.read(reinterpret_cast<char*>(&nb), 4);
    if (!in || std::memcmp(magic, "NNUE", 4) != 0 || ver != 1 || h1 <= 0 || h1 > 256 || nb <= 0 || nb > 8) {
        return false;
    }

    NNUEModel m;
    m.num_features = nf;
    m.h1 = h1;
    m.num_buckets = nb;
    m.w1.resize(static_cast<size_t>(nf) * h1);
    m.b1.resize(h1);
    in.read(reinterpret_cast<char*>(m.w1.data()), m.w1.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(m.b1.data()), m.b1.size() * sizeof(float));

    int in_dim = 2 * h1;
    m.heads.resize(nb);
    for (int b = 0; b < nb; ++b) {
        in.read(reinterpret_cast<char*>(m.heads[b].w2), 32 * in_dim * sizeof(float));
        in.read(reinterpret_cast<char*>(m.heads[b].b2), 32 * sizeof(float));
        in.read(reinterpret_cast<char*>(m.heads[b].w3), 32 * 32 * sizeof(float));
        in.read(reinterpret_cast<char*>(m.heads[b].b3), 32 * sizeof(float));
        in.read(reinterpret_cast<char*>(m.heads[b].w4), 32 * sizeof(float));
        in.read(reinterpret_cast<char*>(&m.heads[b].b4), sizeof(float));
    }
    if (!in) return false;
    m.loaded = true;
    m.loaded_path = path;
    m.loaded_mtime = cur_mtime;
    m.has_mtime = cur_has_mtime;
    g_nnue[game_id] = std::move(m);
    return true;
}

float eval_nnue_head_raw(int game_id, const float* acc_us, const float* acc_them, int bucket) {
    const NNUEModel& m = g_nnue[game_id];
    const int h1 = m.h1;
    const int in_dim = 2 * h1;
    float z0[512];
    for (int k = 0; k < h1; ++k) z0[k] = screlu(acc_us[k]);
    for (int k = 0; k < h1; ++k) z0[h1 + k] = screlu(acc_them[k]);

    const NNUEHead& hd = m.heads[std::min(bucket, m.num_buckets - 1)];
    float l1[32], l2[32];
    for (int r = 0; r < 32; ++r) {
        const float* row = &hd.w2[r * in_dim];
        float s = hd.b2[r];
        for (int i = 0; i < in_dim; ++i) s += row[i] * z0[i];
        l1[r] = screlu(s);
    }
    for (int r = 0; r < 32; ++r) {
        const float* row = &hd.w3[r * 32];
        float s = hd.b3[r];
        for (int i = 0; i < 32; ++i) s += row[i] * l1[i];
        l2[r] = screlu(s);
    }
    float out = hd.b4;
    for (int i = 0; i < 32; ++i) out += hd.w4[i] * l2[i];
    return out;
}

float eval_nnue_board_raw(int game_id, const int8_t* board, int to_move) {
    const NNUEModel& m = g_nnue[game_id];
    if (!m.loaded) return 0.0f;

    const int h1 = m.h1;
    float acc_us[256];
    float acc_them[256];
    std::memcpy(acc_us, m.b1.data(), h1 * sizeof(float));
    std::memcpy(acc_them, m.b1.data(), h1 * sizeof(float));

    auto add_feat = [&](float* acc, int f) {
        const float* row = &m.w1[static_cast<size_t>(f) * h1];
        for (int k = 0; k < h1; ++k) acc[k] += row[k];
    };

    int count = 0;
    if (game_id == GAME_TTT) {
        for (int i = 0; i < 9; ++i) {
            int s = board[i];
            if (s != 0) {
                ++count;
                add_feat(acc_us, (s == to_move ? 0 : 1) * 9 + i);
                add_feat(acc_them, (s == -to_move ? 0 : 1) * 9 + i);
            }
        }
    } else if (game_id == GAME_GOMOKU) {
        init_gomoku_windows();
        for (int i = 0; i < 225; ++i) {
            int s = board[i];
            if (s != 0) {
                ++count;
                add_feat(acc_us, (s == to_move ? 0 : 1) * 225 + i);
                add_feat(acc_them, (s == -to_move ? 0 : 1) * 225 + i);
            }
        }
        if (count > 0) {
            for (const auto& w : g_gomoku_windows) {
                int s0 = board[w.cells[0]], s1 = board[w.cells[1]], s2 = board[w.cells[2]],
                    s3 = board[w.cells[3]], s4 = board[w.cells[4]];
                if (!(s0 | s1 | s2 | s3 | s4)) continue;
                auto enc = [](int s, int p) { return s == 0 ? 0 : (s == p ? 1 : 2); };
                int code_u = enc(s0, to_move) + 3 * enc(s1, to_move) + 9 * enc(s2, to_move) +
                             27 * enc(s3, to_move) + 81 * enc(s4, to_move);
                int code_t = enc(s0, -to_move) + 3 * enc(s1, -to_move) + 9 * enc(s2, -to_move) +
                             27 * enc(s3, -to_move) + 81 * enc(s4, -to_move);
                add_feat(acc_us, 450 + w.group_offset + code_u);
                add_feat(acc_them, 450 + w.group_offset + code_t);
            }
        }
    } else {
        int kb_us = xq_find_kb_board(board, to_move);
        int kb_them = xq_find_kb_board(board, -to_move);
        for (int i = 0; i < 90; ++i) {
            int p = board[i];
            if (p != 0) {
                ++count;
                add_feat(acc_us, xq_halfka_feat(kb_us, p, i, to_move));
                add_feat(acc_them, xq_halfka_feat(kb_them, p, i, -to_move));
            }
        }
    }
    int bucket = nnue_phase_bucket_from_count(game_id, count);
    return eval_nnue_head_raw(game_id, acc_us, acc_them, bucket);
}

float eval_nnue_board(int game_id, const int8_t* board, int to_move) {
    return std::tanh(eval_nnue_board_raw(game_id, board, to_move));
}

// ---------------- ConnectN Rules & Tactical Heuristics ----------------
constexpr int CN_FIVE = 1000000;
constexpr int CN_LIVE_FOUR = 100000;
constexpr int CN_DEAD_FOUR = 10000;
constexpr int CN_GAPPED_FOUR = 9000;
constexpr int CN_LIVE_THREE = 8000;
constexpr int CN_DEAD_THREE = 500;
constexpr int CN_LIVE_TWO = 100;
constexpr int CN_DEAD_TWO = 15;
constexpr int DIRS4[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

int cn_line_pattern_score(int len, int open_ends, bool gapped, int connect) {
    if (len >= connect) return CN_FIVE;
    if (connect == 3) {
        if (open_ends == 0) return 0;
        if (len == 2) return open_ends == 2 ? 500 : 50;
        return 10 * open_ends;
    }
    if (len == 4) {
        if (open_ends == 2 && !gapped) return CN_LIVE_FOUR;
        if (open_ends >= 1 || gapped) return gapped ? CN_GAPPED_FOUR : CN_DEAD_FOUR;
        return 0;
    }
    if (len == 3) {
        if (open_ends == 2) return gapped ? (CN_LIVE_THREE * 3 / 4) : CN_LIVE_THREE;
        if (open_ends == 1) return CN_DEAD_THREE;
        return 0;
    }
    if (len == 2) {
        if (open_ends == 2) return CN_LIVE_TWO;
        if (open_ends == 1) return CN_DEAD_TWO;
        return 0;
    }
    return 0;
}

bool cn_check_win_at(const int8_t* board, int size, int connect, int r, int c) {
    int8_t stone = board[r * size + c];
    if (stone == 0) return false;
    for (int d = 0; d < 4; ++d) {
        int dr = DIRS4[d][0], dc = DIRS4[d][1];
        int cnt = 1;
        for (int sign : {-1, 1}) {
            int nr = r + dr * sign, nc = c + dc * sign;
            while (nr >= 0 && nr < size && nc >= 0 && nc < size && board[nr * size + nc] == stone) {
                ++cnt;
                nr += dr * sign;
                nc += dc * sign;
            }
        }
        if (cnt >= connect) return true;
    }
    return false;
}

int cn_point_score(const int8_t* board, int size, int connect, int row, int col, int player) {
    int score = 0, live_threes = 0, fours = 0;
    for (int d = 0; d < 4; ++d) {
        int dr = DIRS4[d][0], dc = DIRS4[d][1];
        int neg_len = 0, r = row - dr, c = col - dc;
        while (r >= 0 && r < size && c >= 0 && c < size && board[r * size + c] == player) {
            ++neg_len; r -= dr; c -= dc;
        }
        int neg_open = (r >= 0 && r < size && c >= 0 && c < size && board[r * size + c] == 0) ? 1 : 0;
        int neg_gap = 0, neg_after_open = 0;
        if (neg_open && connect == 5) {
            int gr = r - dr, gc = c - dc;
            while (gr >= 0 && gr < size && gc >= 0 && gc < size && board[gr * size + gc] == player) {
                ++neg_gap; gr -= dr; gc -= dc;
            }
            if (neg_gap > 0 && gr >= 0 && gr < size && gc >= 0 && gc < size && board[gr * size + gc] == 0)
                neg_after_open = 1;
        }

        int pos_len = 0;
        r = row + dr; c = col + dc;
        while (r >= 0 && r < size && c >= 0 && c < size && board[r * size + c] == player) {
            ++pos_len; r += dr; c += dc;
        }
        int pos_open = (r >= 0 && r < size && c >= 0 && c < size && board[r * size + c] == 0) ? 1 : 0;
        int pos_gap = 0, pos_after_open = 0;
        if (pos_open && connect == 5) {
            int gr = r + dr, gc = c + dc;
            while (gr >= 0 && gr < size && gc >= 0 && gc < size && board[gr * size + gc] == player) {
                ++pos_gap; gr += dr; gc += dc;
            }
            if (pos_gap > 0 && gr >= 0 && gr < size && gc >= 0 && gc < size && board[gr * size + gc] == 0)
                pos_after_open = 1;
        }

        int len = 1 + neg_len + pos_len;
        if (len >= connect) return CN_FIVE;
        int open_ends = neg_open + pos_open;
        int dir_sc = cn_line_pattern_score(len, open_ends, false, connect);
        if (connect == 5) {
            if (neg_gap > 0)
                dir_sc = std::max(dir_sc, cn_line_pattern_score(std::min(4, len + neg_gap), neg_after_open + pos_open, true, connect));
            if (pos_gap > 0)
                dir_sc = std::max(dir_sc, cn_line_pattern_score(std::min(4, len + pos_gap), neg_open + pos_after_open, true, connect));
        }
        if (dir_sc >= CN_DEAD_FOUR) ++fours;
        else if (dir_sc >= (CN_LIVE_THREE * 3 / 4)) ++live_threes;
        score += dir_sc;
    }
    if (connect == 5) {
        if (fours >= 2 || (fours >= 1 && live_threes >= 1)) score += CN_LIVE_FOUR / 2;
        else if (live_threes >= 2) score += CN_DEAD_FOUR * 2;
    }
    return score;
}

int cn_evaluate(const int8_t* board, int size, int connect, int to_move) {
    int total = 0;
    for (int i = 0; i < size * size; ++i) {
        int player = board[i];
        if (!player) continue;
        int row = i / size, col = i % size;
        for (int d = 0; d < 4; ++d) {
            int dr = DIRS4[d][0], dc = DIRS4[d][1];
            int br = row - dr, bc = col - dc;
            bool b_in = (br >= 0 && br < size && bc >= 0 && bc < size);
            if (b_in && board[br * size + bc] == player) continue;
            int len = 0, r = row, c = col;
            while (r >= 0 && r < size && c >= 0 && c < size && board[r * size + c] == player) {
                ++len; r += dr; c += dc;
            }
            int open_before = (b_in && board[br * size + bc] == 0) ? 1 : 0;
            int open_after = (r >= 0 && r < size && c >= 0 && c < size && board[r * size + c] == 0) ? 1 : 0;
            int open_ends = open_before + open_after;
            bool gapped = false;
            int eff_len = len;
            if (connect == 5 && open_after && len < 4) {
                int gr = r + dr, gc = c + dc, gap_run = 0;
                while (gr >= 0 && gr < size && gc >= 0 && gc < size && board[gr * size + gc] == player) {
                    ++gap_run; gr += dr; gc += dc;
                }
                if (gap_run > 0) {
                    gapped = true;
                    eff_len = std::min(4, len + gap_run);
                    int open_ag = (gr >= 0 && gr < size && gc >= 0 && gc < size && board[gr * size + gc] == 0) ? 1 : 0;
                    open_ends = open_before + open_ag;
                }
            }
            if (open_ends || eff_len >= connect) {
                int pat = cn_line_pattern_score(eff_len, open_ends, gapped, connect);
                if (player == to_move) {
                    if (pat >= CN_GAPPED_FOUR) pat = CN_FIVE / 2;
                    else if (pat >= (CN_LIVE_THREE * 3 / 4)) pat *= 2;
                }
                total += pat * player;
            }
        }
    }
    return total * to_move;
}

int cn_count_winning_cells(int8_t* board, int size, int connect, int player, int* first_win_idx = nullptr) {
    int count = 0;
    for (int i = 0; i < size * size; ++i) {
        if (board[i] != 0) continue;
        board[i] = static_cast<int8_t>(player);
        bool w = cn_check_win_at(board, size, connect, i / size, i % size);
        board[i] = 0;
        if (w) {
            if (first_win_idx && count == 0) *first_win_idx = i;
            ++count;
            if (count >= 2 && !first_win_idx) return count;
        }
    }
    return count;
}

inline bool cn_has_near_player_stone(const int8_t* board, int r, int c, int player) {
    for (int d = 0; d < 4; ++d) {
        int dr = DIRS4[d][0], dc = DIRS4[d][1];
        for (int s : {-2, -1, 1, 2}) {
            int nr = r + dr * s, nc = c + dc * s;
            if (nr >= 0 && nr < 15 && nc >= 0 && nc < 15 && board[nr * 15 + nc] == player) {
                return true;
            }
        }
    }
    return false;
}

// Fast exact count of newly created winning cells after placing `player` at (r, c)
// when `player` currently has 0 winning cells on the board.
int cn_count_local_winning_cells_after(int8_t* board, int r, int c, int player) {
    int count = 0;
    board[r * 15 + c] = static_cast<int8_t>(player);
    for (int d = 0; d < 4 && count < 2; ++d) {
        int dr = DIRS4[d][0], dc = DIRS4[d][1];
        for (int step = -4; step <= 4; ++step) {
            if (step == 0) continue;
            int nr = r + dr * step, nc = c + dc * step;
            if (nr < 0 || nr >= 15 || nc < 0 || nc >= 15) continue;
            int nidx = nr * 15 + nc;
            if (board[nidx] != 0) continue;
            board[nidx] = static_cast<int8_t>(player);
            bool w = cn_check_win_at(board, 15, 5, nr, nc);
            board[nidx] = 0;
            if (w && ++count >= 2) break;
        }
    }
    board[r * 15 + c] = 0;
    return count;
}

bool cn_has_live_four_creation(int8_t* board, int player) {
    for (int i = 0; i < 225; ++i) {
        if (board[i] != 0) continue;
        int r = i / 15, c = i % 15;
        if (!cn_has_near_player_stone(board, r, c, player)) continue;
        if (cn_point_score(board, 15, 5, r, c, player) >= CN_GAPPED_FOUR) {
            if (cn_count_local_winning_cells_after(board, r, c, player) >= 2) return true;
        }
    }
    return false;
}

void cn_generate_candidates(int8_t* board, int size, int connect, int to_move, int limit, int radius, std::vector<Move>& out) {
    out.clear();
    if (size == 3) {
        struct Sc { int sc; Move m; };
        std::vector<Sc> tmp;
        for (int i = 0; i < 9; ++i) {
            if (board[i] == 0) {
                int r = i / 3, c = i % 3;
                int s = cn_point_score(board, 3, 3, r, c, to_move) + cn_point_score(board, 3, 3, r, c, -to_move);
                if (r == 1 && c == 1) s += 5;
                tmp.push_back({s, Move{static_cast<int16_t>(r), static_cast<int16_t>(c), 0, 0}});
            }
        }
        std::sort(tmp.begin(), tmp.end(), [](const Sc& x, const Sc& y) {
            return x.sc != y.sc ? x.sc > y.sc : x.m < y.m;
        });
        for (const auto& it : tmp) out.push_back(it.m);
        return;
    }

    bool any_stone = false;
    uint8_t near_mask[225] = {0};
    for (int i = 0; i < 225; ++i) {
        if (board[i] != 0) {
            any_stone = true;
            int r0 = i / 15, c0 = i % 15;
            for (int r = std::max(0, r0 - radius); r <= std::min(14, r0 + radius); ++r)
                for (int c = std::max(0, c0 - radius); c <= std::min(14, c0 + radius); ++c)
                    if (board[r * 15 + c] == 0) near_mask[r * 15 + c] = 1;
        }
    }
    if (!any_stone) {
        out.push_back(Move{7, 7, 0, 0});
        return;
    }

    struct Cand { int atk; int dfn; Move m; };
    std::vector<Cand> scored;
    std::vector<Move> wins, blocks;
    for (int i = 0; i < 225; ++i) {
        if (!near_mask[i]) continue;
        int r = i / 15, c = i % 15;
        int atk = cn_point_score(board, 15, 5, r, c, to_move);
        int dfn = cn_point_score(board, 15, 5, r, c, -to_move);
        Move mv{static_cast<int16_t>(r), static_cast<int16_t>(c), 0, 0};
        if (atk >= CN_FIVE) wins.push_back(mv);
        else if (dfn >= CN_FIVE) blocks.push_back(mv);
        scored.push_back({atk, dfn, mv});
    }
    if (!wins.empty()) { out = std::move(wins); return; }
    if (!blocks.empty()) { out = std::move(blocks); return; }

    struct Rk { int has_threat; int prio; Move m; };
    std::vector<Rk> ranked;
    std::vector<Move> forks, defenses;
    for (const auto& cd : scored) {
        int idx = cd.m.a * 15 + cd.m.b;
        int attacking = 0, defending = 0;
        if (cd.atk >= CN_GAPPED_FOUR) {
            board[idx] = static_cast<int8_t>(to_move);
            attacking = cn_count_winning_cells(board, 15, 5, to_move);
            board[idx] = 0;
        }
        if (cd.dfn >= CN_GAPPED_FOUR) {
            board[idx] = static_cast<int8_t>(-to_move);
            defending = cn_count_winning_cells(board, 15, 5, -to_move);
            board[idx] = 0;
        }
        if (attacking >= 2) forks.push_back(cd.m);
        if (defending >= 2) defenses.push_back(cd.m);
        int threat_bonus = (attacking == 1 ? 45000 : 0) + (defending == 1 ? 55000 : 0);
        ranked.push_back({0, 11 * cd.atk + 10 * cd.dfn + threat_bonus, cd.m});
    }
    if (!forks.empty()) { out = std::move(forks); return; }

    std::sort(ranked.begin(), ranked.end(), [](const Rk& x, const Rk& y) {
        if (x.prio != y.prio) return x.prio > y.prio;
        return x.m < y.m;
    });
    for (const auto& d : defenses) out.push_back(d);
    int cap = std::max(limit, static_cast<int>(defenses.size()));
    for (const auto& r : ranked) {
        if (static_cast<int>(out.size()) >= cap) break;
        if (std::find(defenses.begin(), defenses.end(), r.m) == defenses.end())
            out.push_back(r.m);
    }
}

// ---------------- Xiangqi Rules & Tactical Heuristics ----------------
constexpr int XQ_GEN = 1, XQ_ADV = 2, XQ_ELE = 3, XQ_HRS = 4, XQ_ROK = 5, XQ_CAN = 6, XQ_SOL = 7;
constexpr int XQ_VALS[8] = {0, 100000, 200, 200, 400, 900, 450, 100};
constexpr int XQ_ORTH[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
constexpr int XQ_DIAG[4][2] = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
constexpr int XQ_HORSE[8][4] = {
    {-2, -1, -1, 0}, {-2, 1, -1, 0}, {2, -1, 1, 0}, {2, 1, 1, 0},
    {-1, -2, 0, -1}, {1, -2, 0, -1}, {-1, 2, 0, 1}, {1, 2, 0, 1}
};

inline bool xq_in_palace(int r, int c, int p) {
    if (c < 3 || c > 5) return false;
    return p == 1 ? (r >= 7 && r <= 9) : (r >= 0 && r <= 2);
}

inline bool xq_in_own_half(int r, int p) {
    return p == 1 ? (r >= 5 && r <= 9) : (r >= 0 && r <= 4);
}

int xq_find_general(const int8_t* board, int p) {
    int8_t target = static_cast<int8_t>(XQ_GEN * p);
    if (p == 1) {
        for (int r : {9, 8, 7})
            for (int c : {4, 3, 5})
                if (board[r * 9 + c] == target) return r * 9 + c;
    } else {
        for (int r : {0, 1, 2})
            for (int c : {4, 3, 5})
                if (board[r * 9 + c] == target) return r * 9 + c;
    }
    for (int i = 0; i < 90; ++i)
        if (board[i] == target) return i;
    return -1;
}

bool xq_is_in_check(const int8_t* board, int p, int gen_idx = -2) {
    if (gen_idx == -2) gen_idx = xq_find_general(board, p);
    if (gen_idx < 0) return true;
    int gr = gen_idx / 9, gc = gen_idx % 9;
    int enemy = -p;
    int8_t e_rok = static_cast<int8_t>(enemy * XQ_ROK);
    int8_t e_gen = static_cast<int8_t>(enemy * XQ_GEN);
    int8_t e_can = static_cast<int8_t>(enemy * XQ_CAN);

    for (int d = 0; d < 4; ++d) {
        int dr = XQ_ORTH[d][0], dc = XQ_ORTH[d][1];
        int screens = 0, r = gr + dr, c = gc + dc;
        while (r >= 0 && r < 10 && c >= 0 && c < 9) {
            int8_t sq = board[r * 9 + c];
            if (sq != 0) {
                if (screens == 0) {
                    if (sq == e_rok || sq == e_gen) return true;
                } else if (screens == 1) {
                    if (sq == e_can) return true;
                    break;
                }
                ++screens;
                if (screens > 1) break;
            }
            r += dr; c += dc;
        }
    }

    int8_t e_hrs = static_cast<int8_t>(enemy * XQ_HRS);
    for (int d = 0; d < 8; ++d) {
        int hr = gr - XQ_HORSE[d][0], hc = gc - XQ_HORSE[d][1];
        if (hr >= 0 && hr < 10 && hc >= 0 && hc < 9 && board[hr * 9 + hc] == e_hrs) {
            if (board[(hr + XQ_HORSE[d][2]) * 9 + (hc + XQ_HORSE[d][3])] == 0) return true;
        }
    }

    int8_t e_sol = static_cast<int8_t>(enemy * XQ_SOL);
    int e_fwd = enemy == 1 ? -1 : 1;
    int sr = gr - e_fwd;
    if (sr >= 0 && sr < 10 && board[sr * 9 + gc] == e_sol) return true;
    if (gc > 0 && board[gr * 9 + gc - 1] == e_sol) return true;
    if (gc < 8 && board[gr * 9 + gc + 1] == e_sol) return true;
    return false;
}

template <typename Callback>
void xq_for_pseudo_moves(const int8_t* board, int r, int c, int8_t piece, Callback&& cb) {
    int p = piece > 0 ? 1 : -1;
    int kind = std::abs(piece);
    int16_t sr = static_cast<int16_t>(r), sc = static_cast<int16_t>(c);
    if (kind == XQ_GEN) {
        for (auto& d : XQ_ORTH) {
            int nr = r + d[0], nc = c + d[1];
            if (xq_in_palace(nr, nc, p) && board[nr * 9 + nc] * p <= 0)
                if (!cb(Move{sr, sc, static_cast<int16_t>(nr), static_cast<int16_t>(nc)})) return;
        }
    } else if (kind == XQ_ADV) {
        for (auto& d : XQ_DIAG) {
            int nr = r + d[0], nc = c + d[1];
            if (xq_in_palace(nr, nc, p) && board[nr * 9 + nc] * p <= 0)
                if (!cb(Move{sr, sc, static_cast<int16_t>(nr), static_cast<int16_t>(nc)})) return;
        }
    } else if (kind == XQ_ELE) {
        for (auto& d : XQ_DIAG) {
            int nr = r + 2 * d[0], nc = c + 2 * d[1];
            if (nr >= 0 && nr < 10 && nc >= 0 && nc < 9 && xq_in_own_half(nr, p)) {
                if (board[(r + d[0]) * 9 + (c + d[1])] == 0 && board[nr * 9 + nc] * p <= 0)
                    if (!cb(Move{sr, sc, static_cast<int16_t>(nr), static_cast<int16_t>(nc)})) return;
            }
        }
    } else if (kind == XQ_HRS) {
        for (auto& d : XQ_HORSE) {
            int nr = r + d[0], nc = c + d[1];
            if (nr >= 0 && nr < 10 && nc >= 0 && nc < 9) {
                if (board[(r + d[2]) * 9 + (c + d[3])] == 0 && board[nr * 9 + nc] * p <= 0)
                    if (!cb(Move{sr, sc, static_cast<int16_t>(nr), static_cast<int16_t>(nc)})) return;
            }
        }
    } else if (kind == XQ_ROK) {
        for (auto& d : XQ_ORTH) {
            int nr = r + d[0], nc = c + d[1];
            while (nr >= 0 && nr < 10 && nc >= 0 && nc < 9) {
                int8_t t = board[nr * 9 + nc];
                if (t == 0) {
                    if (!cb(Move{sr, sc, static_cast<int16_t>(nr), static_cast<int16_t>(nc)})) return;
                } else {
                    if (t * p < 0)
                        if (!cb(Move{sr, sc, static_cast<int16_t>(nr), static_cast<int16_t>(nc)})) return;
                    break;
                }
                nr += d[0]; nc += d[1];
            }
        }
    } else if (kind == XQ_CAN) {
        for (auto& d : XQ_ORTH) {
            int nr = r + d[0], nc = c + d[1];
            bool jumped = false;
            while (nr >= 0 && nr < 10 && nc >= 0 && nc < 9) {
                int8_t t = board[nr * 9 + nc];
                if (!jumped) {
                    if (t == 0) {
                        if (!cb(Move{sr, sc, static_cast<int16_t>(nr), static_cast<int16_t>(nc)})) return;
                    } else jumped = true;
                } else if (t != 0) {
                    if (t * p < 0)
                        if (!cb(Move{sr, sc, static_cast<int16_t>(nr), static_cast<int16_t>(nc)})) return;
                    break;
                }
                nr += d[0]; nc += d[1];
            }
        }
    } else if (kind == XQ_SOL) {
        int fwd = p == 1 ? -1 : 1;
        int nr = r + fwd;
        if (nr >= 0 && nr < 10 && board[nr * 9 + c] * p <= 0)
            if (!cb(Move{sr, sc, static_cast<int16_t>(nr), sc})) return;
        if (!xq_in_own_half(r, p)) {
            for (int dc : {-1, 1}) {
                int nc = c + dc;
                if (nc >= 0 && nc < 9 && board[r * 9 + nc] * p <= 0)
                    if (!cb(Move{sr, sc, sr, static_cast<int16_t>(nc)})) return;
            }
        }
    }
}

bool xq_is_legal_step(int8_t* board, const Move& m, int p, int gen_idx, bool cur_in_check) {
    int fi = m.a * 9 + m.b, ti = m.c * 9 + m.d;
    int8_t mv_p = board[fi];
    bool is_gen = std::abs(mv_p) == XQ_GEN;
    if (!cur_in_check && !is_gen && gen_idx >= 0) {
        int gr = gen_idx / 9, gc = gen_idx % 9;
        if (m.a != gr && m.b != gc && m.c != gr && m.d != gc &&
            (std::abs(m.a - gr) > 2 || std::abs(m.b - gc) > 2)) {
            return true;
        }
    }
    int8_t cap = board[ti];
    board[fi] = 0; board[ti] = mv_p;
    int new_gen = is_gen ? ti : gen_idx;
    bool chk = xq_is_in_check(board, p, new_gen);
    board[fi] = mv_p; board[ti] = cap;
    return !chk;
}

bool xq_first_legal_move(int8_t* board, int p, int gen_idx, Move& out_mv) {
    if (gen_idx == -2) gen_idx = xq_find_general(board, p);
    if (gen_idx < 0) return false;
    bool in_chk = xq_is_in_check(board, p, gen_idx);
    bool found = false;
    for (int i = 0; i < 90 && !found; ++i) {
        int idx = p == 1 ? (89 - i) : i;
        int8_t pc = board[idx];
        if (pc * p > 0) {
            xq_for_pseudo_moves(board, idx / 9, idx % 9, pc, [&](const Move& m) {
                if (xq_is_legal_step(board, m, p, gen_idx, in_chk)) {
                    out_mv = m;
                    found = true;
                    return false;
                }
                return true;
            });
        }
    }
    return found;
}

bool xq_has_legal_move(int8_t* board, int p, int gen_idx = -2) {
    Move dummy{};
    return xq_first_legal_move(board, p, gen_idx, dummy);
}

bool xq_is_pseudo_move(const int8_t* board, const Move& target_mv) {
    int fi = target_mv.a * 9 + target_mv.b;
    int8_t pc = board[fi];
    if (pc == 0) return false;
    bool ok = false;
    xq_for_pseudo_moves(board, target_mv.a, target_mv.b, pc, [&](const Move& m) {
        if (m == target_mv) {
            ok = true;
            return false;
        }
        return true;
    });
    return ok;
}

void xq_generate_legal(int8_t* board, int p, std::vector<Move>& out) {
    out.clear();
    int gen_idx = xq_find_general(board, p);
    if (gen_idx < 0) return;
    bool in_chk = xq_is_in_check(board, p, gen_idx);
    for (int idx = 0; idx < 90; ++idx) {
        int8_t pc = board[idx];
        if (pc * p > 0) {
            xq_for_pseudo_moves(board, idx / 9, idx % 9, pc, [&](const Move& m) {
                if (xq_is_legal_step(board, m, p, gen_idx, in_chk)) out.push_back(m);
                return true;
            });
        }
    }
}

int xq_piece_pos_val(int8_t piece, int row, int col) {
    int p = piece > 0 ? 1 : -1;
    int kind = std::abs(piece);
    int base = XQ_VALS[kind];
    int rel_row = p == 1 ? row : (9 - row);
    int center_bonus = (4 - std::abs(4 - col)) * 4;
    if (kind == XQ_SOL) {
        if (rel_row <= 4) {
            int adv = (4 - rel_row) * 20;
            int pal = (rel_row >= 1 && rel_row <= 3 && col >= 3 && col <= 5) ? 25 : 0;
            return 200 + adv + center_bonus + pal;
        }
        return 100 + (6 - rel_row) * 5;
    }
    if (kind == XQ_HRS || kind == XQ_ROK || kind == XQ_CAN) {
        int dev = std::min(3, std::max(0, 9 - rel_row)) * 12;
        int cent = (4 - std::abs(4 - col)) * (kind == XQ_HRS ? 12 : 8);
        int rim = (col == 0 || col == 8) ? 20 : 0;
        return base + dev + cent - rim;
    }
    return base;
}

int xq_evaluate(const int8_t* board, int to_move) {
    int total = 0;
    for (int i = 0; i < 90; ++i) {
        int8_t pc = board[i];
        if (!pc) continue;
        int v = xq_piece_pos_val(pc, i / 9, i % 9);
        total += pc > 0 ? v : -v;
    }
    if (xq_is_in_check(board, -to_move)) total += to_move * 60;
    return total * to_move;
}

int xq_min_attacker(const int8_t* board, int tr, int tc, int att_side, int excl = -1) {
    int p = att_side;
    int8_t p_sol = static_cast<int8_t>(p * XQ_SOL);
    int fwd = p == 1 ? -1 : 1;
    int sr = tr - fwd;
    if (sr >= 0 && sr < 10) {
        int idx = sr * 9 + tc;
        if (idx != excl && board[idx] == p_sol) return 100;
    }
    if (!xq_in_own_half(tr, p)) {
        if (tc > 0) { int idx = tr * 9 + tc - 1; if (idx != excl && board[idx] == p_sol) return 100; }
        if (tc < 8) { int idx = tr * 9 + tc + 1; if (idx != excl && board[idx] == p_sol) return 100; }
    }
    if (xq_in_palace(tr, tc, p)) {
        int8_t p_adv = static_cast<int8_t>(p * XQ_ADV);
        for (auto& d : XQ_DIAG) {
            int nr = tr + d[0], nc = tc + d[1];
            if (xq_in_palace(nr, nc, p)) {
                int idx = nr * 9 + nc;
                if (idx != excl && board[idx] == p_adv) return 200;
            }
        }
    }
    if (xq_in_own_half(tr, p)) {
        int8_t p_ele = static_cast<int8_t>(p * XQ_ELE);
        for (auto& d : XQ_DIAG) {
            int nr = tr + 2 * d[0], nc = tc + 2 * d[1];
            if (nr >= 0 && nr < 10 && nc >= 0 && nc < 9 && xq_in_own_half(nr, p)) {
                if (board[(tr + d[0]) * 9 + (tc + d[1])] == 0) {
                    int idx = nr * 9 + nc;
                    if (idx != excl && board[idx] == p_ele) return 200;
                }
            }
        }
    }
    int8_t p_hrs = static_cast<int8_t>(p * XQ_HRS);
    for (auto& d : XQ_HORSE) {
        int hr = tr - d[0], hc = tc - d[1];
        if (hr >= 0 && hr < 10 && hc >= 0 && hc < 9) {
            int idx = hr * 9 + hc;
            if (idx != excl && board[idx] == p_hrs && board[(hr + d[2]) * 9 + (hc + d[3])] == 0)
                return 400;
        }
    }
    int best = 1000000;
    int8_t p_rok = static_cast<int8_t>(p * XQ_ROK);
    int8_t p_can = static_cast<int8_t>(p * XQ_CAN);
    int8_t p_gen = static_cast<int8_t>(p * XQ_GEN);
    for (auto& d : XQ_ORTH) {
        int screens = 0, r = tr + d[0], c = tc + d[1], steps = 1;
        while (r >= 0 && r < 10 && c >= 0 && c < 9) {
            int idx = r * 9 + c;
            int8_t sq = board[idx];
            if (sq != 0) {
                if (screens == 0) {
                    if (idx != excl) {
                        if (sq == p_rok) best = std::min(best, 900);
                        else if (sq == p_gen && steps == 1 && xq_in_palace(tr, tc, p)) best = std::min(best, 100000);
                    }
                    screens = 1;
                } else {
                    if (idx != excl && sq == p_can) return 450;
                    break;
                }
            }
            r += d[0]; c += d[1]; ++steps;
        }
    }
    return best == 1000000 ? 0 : best;
}

void xq_generate_candidates(
    int8_t* board,
    int p,
    int limit,
    std::vector<Move>& out,
    int halfmove_clock = 0,
    int max_halfmoves = 120
) {
    std::vector<Move> legal;
    xq_generate_legal(board, p, legal);
    out.clear();
    if (legal.empty()) return;

    bool self_in_check = xq_is_in_check(board, p);
    int enemy = -p;
    int e_gen = xq_find_general(board, enemy);
    Move witness{};
    bool has_witness = xq_first_legal_move(board, enemy, e_gen, witness);

    struct Ranked { int tier; int sc; int chk; Move m; };
    std::vector<Ranked> ranked;
    std::vector<Move> wins;
    ranked.reserve(legal.size());

    for (const auto& m : legal) {
        int fi = m.a * 9 + m.b, ti = m.c * 9 + m.d;
        int8_t pc = board[fi], cap = board[ti];
        int prio = (cap ? XQ_VALS[std::abs(cap)] : 0) +
                   xq_piece_pos_val(pc, m.c, m.d) - xq_piece_pos_val(pc, m.a, m.b);

        board[fi] = 0; board[ti] = pc;
        if (std::abs(cap) == XQ_GEN) {
            wins.push_back(m);
        } else {
            bool chk = xq_is_in_check(board, enemy, e_gen);
            bool enemy_has_move = false;
            if (chk) {
                enemy_has_move = xq_has_legal_move(board, enemy, e_gen);
            } else {
                if (has_witness) {
                    int wfi = witness.a * 9 + witness.b;
                    int wti = witness.c * 9 + witness.d;
                    if (board[wfi] * enemy > 0 && board[wti] * enemy <= 0 &&
                        xq_is_pseudo_move(board, witness) &&
                        xq_is_legal_step(board, witness, enemy, e_gen, false)) {
                        enemy_has_move = true;
                    }
                }
                if (!enemy_has_move) {
                    Move new_w{};
                    if (xq_first_legal_move(board, enemy, e_gen, new_w)) {
                        witness = new_w;
                        has_witness = true;
                        enemy_has_move = true;
                    }
                }
            }

            if (!enemy_has_move) {
                int next_clock = (cap != 0) ? 0 : (halfmove_clock + 1);
                if (next_clock < max_halfmoves) {
                    wins.push_back(m);
                } else {
                    ranked.push_back({1, -xq_evaluate(board, enemy), 0, m});
                }
            } else {
                int loss = 0;
                for (int idx = 0; idx < 90; ++idx) {
                    int8_t sq = board[idx];
                    if (sq * p > 0 && std::abs(sq) != XQ_GEN) {
                        int r = idx / 9, c = idx % 9;
                        int e_att = xq_min_attacker(board, r, c, enemy);
                        if (e_att > 0) {
                            int vp = XQ_VALS[std::abs(sq)];
                            int o_def = xq_min_attacker(board, r, c, p, idx);
                            int mat_loss = (o_def == 0) ? vp : std::max(0, vp - e_att);
                            if (mat_loss > loss) loss = mat_loss;
                        }
                    }
                }
                ranked.push_back({1, prio - loss, chk ? 1 : 0, m});
            }
        }
        board[fi] = pc; board[ti] = cap;
    }

    if (!wins.empty()) { out = std::move(wins); return; }
    std::sort(ranked.begin(), ranked.end(), [](const Ranked& x, const Ranked& y) {
        if (x.sc != y.sc) return x.sc > y.sc;
        if (x.chk != y.chk) return x.chk > y.chk;
        return x.m < y.m;
    });
    int cap = (self_in_check || limit <= 0) ? static_cast<int>(ranked.size()) : std::min(limit, static_cast<int>(ranked.size()));
    for (int i = 0; i < cap; ++i) out.push_back(ranked[i].m);
}

// ---------------- Unified PVS + Quiescence + TT Search ----------------
struct TTEntry {
    uint64_t key = 0;
    int64_t value = 0;
    Move best_move{};
    int16_t depth = -1;
    uint8_t flag = TT_EXACT;
};

constexpr size_t TT_SIZE = 1 << 18;
constexpr size_t TT_MASK = TT_SIZE - 1;

struct SearchAborted {};

struct SearchCtx {
    int game_id;
    int size;
    int connect;
    int max_candidates;
    int radius;
    int max_halfmoves;
    bool alpha_beta;
    bool pvs;
    bool quiescence;
    int eval_mode; // 0 = heuristic, 1 = nnue (legacy hybrid), 2 = pure_nnue (0% heuristic)
    bool can_abort = false;
    std::chrono::steady_clock::time_point deadline;

    int8_t board[225]{};
    int empty_count = 0;
    Move last_move{};
    bool has_last = false;
    int halfmove_clock = 0;
    uint64_t zobrist = 0;
    std::vector<uint64_t> history;

    struct AccEntry {
        float p1[256];
        float m1[256];
        int count = 0;
        int kb_p1 = 4;
        int kb_m1 = 4;
    };
    std::vector<AccEntry> acc_stack;
    int acc_sp = 0;
    bool use_inc_acc = false;

    std::vector<TTEntry> tt;
    Move killers[128][2]{};
    int64_t nodes = 0;
    int64_t cutoffs = 0;

    SearchCtx() : tt(TT_SIZE) {}

    inline void acc_add_feat(float* acc, int f) const {
        const NNUEModel& m = g_nnue[game_id];
        const int h1 = m.h1;
        const float* row = &m.w1[static_cast<size_t>(f) * h1];
        for (int k = 0; k < h1; ++k) acc[k] += row[k];
    }

    inline void acc_sub_feat(float* acc, int f) const {
        const NNUEModel& m = g_nnue[game_id];
        const int h1 = m.h1;
        const float* row = &m.w1[static_cast<size_t>(f) * h1];
        for (int k = 0; k < h1; ++k) acc[k] -= row[k];
    }

    void refresh_xq_persp(float* acc, int kb, int persp) const {
        const NNUEModel& m = g_nnue[game_id];
        std::memcpy(acc, m.b1.data(), m.h1 * sizeof(float));
        for (int i = 0; i < 90; ++i) {
            int p = board[i];
            if (p != 0) acc_add_feat(acc, xq_halfka_feat(kb, p, i, persp));
        }
    }

    void init_root_accumulator() {
        use_inc_acc = false;
        acc_sp = 0;
        if ((eval_mode != 1 && eval_mode != 2) || !g_nnue[game_id].loaded) return;
        const NNUEModel& m = g_nnue[game_id];
        acc_stack.resize(256);
        AccEntry& root = acc_stack[0];
        std::memcpy(root.p1, m.b1.data(), m.h1 * sizeof(float));
        std::memcpy(root.m1, m.b1.data(), m.h1 * sizeof(float));
        root.count = 0;
        root.kb_p1 = 4;
        root.kb_m1 = 4;

        if (game_id == GAME_TTT) {
            for (int i = 0; i < 9; ++i) {
                int s = board[i];
                if (s != 0) {
                    ++root.count;
                    acc_add_feat(root.p1, (s == 1 ? 0 : 1) * 9 + i);
                    acc_add_feat(root.m1, (s == -1 ? 0 : 1) * 9 + i);
                }
            }
        } else if (game_id == GAME_GOMOKU) {
            init_gomoku_windows();
            for (int i = 0; i < 225; ++i) {
                int s = board[i];
                if (s != 0) {
                    ++root.count;
                    acc_add_feat(root.p1, (s == 1 ? 0 : 1) * 225 + i);
                    acc_add_feat(root.m1, (s == -1 ? 0 : 1) * 225 + i);
                }
            }
            if (root.count > 0) {
                for (const auto& w : g_gomoku_windows) {
                    int s0 = board[w.cells[0]], s1 = board[w.cells[1]], s2 = board[w.cells[2]],
                        s3 = board[w.cells[3]], s4 = board[w.cells[4]];
                    if (!(s0 | s1 | s2 | s3 | s4)) continue;
                    auto enc = [](int s, int p) { return s == 0 ? 0 : (s == p ? 1 : 2); };
                    int code_p1 = enc(s0, 1) + 3 * enc(s1, 1) + 9 * enc(s2, 1) + 27 * enc(s3, 1) + 81 * enc(s4, 1);
                    int code_m1 = enc(s0, -1) + 3 * enc(s1, -1) + 9 * enc(s2, -1) + 27 * enc(s3, -1) + 81 * enc(s4, -1);
                    acc_add_feat(root.p1, 450 + w.group_offset + code_p1);
                    acc_add_feat(root.m1, 450 + w.group_offset + code_m1);
                }
            }
        } else {
            root.kb_p1 = xq_find_kb_board(board, 1);
            root.kb_m1 = xq_find_kb_board(board, -1);
            for (int i = 0; i < 90; ++i) {
                int p = board[i];
                if (p != 0) {
                    ++root.count;
                    acc_add_feat(root.p1, xq_halfka_feat(root.kb_p1, p, i, 1));
                    acc_add_feat(root.m1, xq_halfka_feat(root.kb_m1, p, i, -1));
                }
            }
        }
        use_inc_acc = true;
    }

    float eval_current_nnue_raw(int to_move) const {
        if (use_inc_acc && acc_sp < static_cast<int>(acc_stack.size())) {
            const AccEntry& e = acc_stack[acc_sp];
            const float* acc_us = (to_move == 1) ? e.p1 : e.m1;
            const float* acc_them = (to_move == 1) ? e.m1 : e.p1;
            int bucket = nnue_phase_bucket_from_count(game_id, e.count);
            return eval_nnue_head_raw(game_id, acc_us, acc_them, bucket);
        }
        return eval_nnue_board_raw(game_id, board, to_move);
    }

    inline void check_time() {
        if (can_abort && (nodes & 511) == 0) {
            if (std::chrono::steady_clock::now() >= deadline) throw SearchAborted{};
        }
    }

    bool is_rep_draw() const {
        if (game_id != GAME_XIANGQI) return false;
        if (halfmove_clock >= max_halfmoves) return true;
        int cnt = 0;
        for (int i = static_cast<int>(history.size()) - 1; i >= 0; --i) {
            if (history[i] == zobrist && ++cnt >= 3) return true;
        }
        return false;
    }

    int outcome(int to_move) {
        if (game_id != GAME_XIANGQI) {
            if (has_last && cn_check_win_at(board, size, connect, last_move.a, last_move.b))
                return board[last_move.a * size + last_move.b];
            return empty_count == 0 ? 0 : 99; // 99 = ongoing
        }
        if (xq_find_general(board, 1) < 0) return -1;
        if (xq_find_general(board, -1) < 0) return 1;
        if (is_rep_draw()) return 0;
        if (!xq_has_legal_move(board, to_move)) return -to_move;
        return 99;
    }

    int64_t leaf_eval(int to_move, bool skip_gomoku_tactics = false) {
        if (game_id == GAME_GOMOKU && !skip_gomoku_tactics) {
            if (cn_count_winning_cells(board, 15, 5, to_move) >= 1) return WIN_SCORE - 1;
            int e_wins = cn_count_winning_cells(board, 15, 5, -to_move);
            if (e_wins >= 2) return -WIN_SCORE + 2;
            if (e_wins == 0 && cn_has_live_four_creation(board, to_move)) return WIN_SCORE - 3;
        }
        if (eval_mode == 2) {
            if (!g_nnue[game_id].loaded) return 0;
            float raw_logit = eval_current_nnue_raw(to_move);
            float pure_scale = (game_id == GAME_XIANGQI) ? 400.0f : (game_id == GAME_GOMOKU ? 3500.0f : 300.0f);
            int64_t sc = static_cast<int64_t>(std::llround(raw_logit * pure_scale));
            constexpr int64_t MAX_NNUE_SC = WIN_SCORE / 4;
            if (sc > MAX_NNUE_SC) sc = MAX_NNUE_SC;
            else if (sc < -MAX_NNUE_SC) sc = -MAX_NNUE_SC;
            return sc;
        }
        int64_t h_val = (game_id == GAME_XIANGQI)
                            ? xq_evaluate(board, to_move)
                            : cn_evaluate(board, size, connect, to_move);
        if (eval_mode == 1 && g_nnue[game_id].loaded) {
            float nv = std::tanh(eval_current_nnue_raw(to_move));
            float n_scale = (game_id == GAME_XIANGQI) ? 75.0f : (game_id == GAME_GOMOKU ? 3500.0f : 300.0f);
            return h_val + static_cast<int64_t>(std::llround(nv * n_scale));
        }
        return h_val;
    }

    struct Undo {
        Move prev_last;
        bool prev_has_last;
        int prev_clock;
        uint64_t prev_zob;
        int8_t captured;
        bool pushed_acc;
    };

    Undo do_move(const Move& m, int to_move) {
        Undo u{last_move, has_last, halfmove_clock, zobrist, 0, false};
        if (game_id != GAME_XIANGQI) {
            int idx = m.a * size + m.b;
            if (use_inc_acc && acc_sp + 1 < static_cast<int>(acc_stack.size())) {
                const int h1 = g_nnue[game_id].h1;
                AccEntry& cur = acc_stack[acc_sp];
                AccEntry& nxt = acc_stack[acc_sp + 1];
                std::memcpy(nxt.p1, cur.p1, h1 * sizeof(float));
                std::memcpy(nxt.m1, cur.m1, h1 * sizeof(float));
                nxt.count = cur.count + 1;
                nxt.kb_p1 = cur.kb_p1;
                nxt.kb_m1 = cur.kb_m1;
                if (game_id == GAME_TTT) {
                    acc_add_feat(nxt.p1, (to_move == 1 ? 0 : 1) * 9 + idx);
                    acc_add_feat(nxt.m1, (to_move == -1 ? 0 : 1) * 9 + idx);
                } else {
                    acc_add_feat(nxt.p1, (to_move == 1 ? 0 : 1) * 225 + idx);
                    acc_add_feat(nxt.m1, (to_move == -1 ? 0 : 1) * 225 + idx);
                    auto enc = [](int s, int p) { return s == 0 ? 0 : (s == p ? 1 : 2); };
                    int add_p1 = (to_move == 1) ? 1 : 2;
                    int add_m1 = (to_move == -1) ? 1 : 2;
                    for (const auto& ref : g_gomoku_cell_windows[idx]) {
                        const auto& w = g_gomoku_windows[ref.win_id];
                        int s0 = board[w.cells[0]], s1 = board[w.cells[1]], s2 = board[w.cells[2]],
                            s3 = board[w.cells[3]], s4 = board[w.cells[4]];
                        int old_p1 = enc(s0, 1) + 3 * enc(s1, 1) + 9 * enc(s2, 1) + 27 * enc(s3, 1) + 81 * enc(s4, 1);
                        int old_m1 = enc(s0, -1) + 3 * enc(s1, -1) + 9 * enc(s2, -1) + 27 * enc(s3, -1) + 81 * enc(s4, -1);
                        if (old_p1 != 0) {
                            acc_sub_feat(nxt.p1, 450 + w.group_offset + old_p1);
                            acc_sub_feat(nxt.m1, 450 + w.group_offset + old_m1);
                        }
                        int new_p1 = old_p1 + add_p1 * NNUE_POW3[ref.pos];
                        int new_m1 = old_m1 + add_m1 * NNUE_POW3[ref.pos];
                        acc_add_feat(nxt.p1, 450 + w.group_offset + new_p1);
                        acc_add_feat(nxt.m1, 450 + w.group_offset + new_m1);
                    }
                }
                ++acc_sp;
                u.pushed_acc = true;
            }
            board[idx] = static_cast<int8_t>(to_move);
            --empty_count;
            zobrist ^= ZOB.cn_piece[to_move == 1 ? 0 : 1][idx] ^ ZOB.cn_turn;
        } else {
            int fi = m.a * 9 + m.b, ti = m.c * 9 + m.d;
            int8_t pc = board[fi];
            u.captured = board[ti];
            board[fi] = 0; board[ti] = pc;
            if (use_inc_acc && acc_sp + 1 < static_cast<int>(acc_stack.size())) {
                const int h1 = g_nnue[game_id].h1;
                AccEntry& cur = acc_stack[acc_sp];
                AccEntry& nxt = acc_stack[acc_sp + 1];
                nxt.count = cur.count - (u.captured != 0 ? 1 : 0);
                nxt.kb_p1 = cur.kb_p1;
                nxt.kb_m1 = cur.kb_m1;

                if (pc == 1 || u.captured == 1) {
                    nxt.kb_p1 = xq_find_kb_board(board, 1);
                    refresh_xq_persp(nxt.p1, nxt.kb_p1, 1);
                } else {
                    std::memcpy(nxt.p1, cur.p1, h1 * sizeof(float));
                    acc_sub_feat(nxt.p1, xq_halfka_feat(nxt.kb_p1, pc, fi, 1));
                    acc_add_feat(nxt.p1, xq_halfka_feat(nxt.kb_p1, pc, ti, 1));
                    if (u.captured != 0) acc_sub_feat(nxt.p1, xq_halfka_feat(nxt.kb_p1, u.captured, ti, 1));
                }

                if (pc == -1 || u.captured == -1) {
                    nxt.kb_m1 = xq_find_kb_board(board, -1);
                    refresh_xq_persp(nxt.m1, nxt.kb_m1, -1);
                } else {
                    std::memcpy(nxt.m1, cur.m1, h1 * sizeof(float));
                    acc_sub_feat(nxt.m1, xq_halfka_feat(nxt.kb_m1, pc, fi, -1));
                    acc_add_feat(nxt.m1, xq_halfka_feat(nxt.kb_m1, pc, ti, -1));
                    if (u.captured != 0) acc_sub_feat(nxt.m1, xq_halfka_feat(nxt.kb_m1, u.captured, ti, -1));
                }
                ++acc_sp;
                u.pushed_acc = true;
            }
            zobrist ^= ZOB.xq_piece[pc + 7][fi] ^ ZOB.xq_piece[pc + 7][ti] ^ ZOB.xq_turn;
            if (u.captured != 0) zobrist ^= ZOB.xq_piece[u.captured + 7][ti];
            halfmove_clock = (u.captured != 0) ? 0 : (halfmove_clock + 1);
            history.push_back(zobrist);
        }
        last_move = m;
        has_last = true;
        return u;
    }

    void undo_move(const Move& m, int to_move, const Undo& u) {
        if (game_id != GAME_XIANGQI) {
            board[m.a * size + m.b] = 0;
            ++empty_count;
        } else {
            int fi = m.a * 9 + m.b, ti = m.c * 9 + m.d;
            board[fi] = board[ti];
            board[ti] = u.captured;
            history.pop_back();
        }
        if (u.pushed_acc && acc_sp > 0) --acc_sp;
        last_move = u.prev_last;
        has_last = u.prev_has_last;
        halfmove_clock = u.prev_clock;
        zobrist = u.prev_zob;
        (void)to_move;
    }

    int64_t quiesce(int to_move, int64_t alpha, int64_t beta, int q_depth, int ply) {
        ++nodes;
        check_time();
        int out = outcome(to_move);
        if (out != 99) return out == 0 ? 0 : out * to_move * (WIN_SCORE - ply);
        int max_qd = (game_id == GAME_GOMOKU) ? 8 : 4;
        if (q_depth >= max_qd) return leaf_eval(to_move);

        if (game_id == GAME_XIANGQI) {
            if (xq_is_in_check(board, to_move)) {
                std::vector<Move> evasions;
                xq_generate_candidates(board, to_move, 8, evasions, halfmove_clock, max_halfmoves);
                if (evasions.empty()) return -(WIN_SCORE - ply);
                int64_t best_q = -WIN_SCORE * 2;
                for (const auto& mv : evasions) {
                    Undo u = do_move(mv, to_move);
                    int64_t val = -quiesce(-to_move, -beta, -alpha, q_depth + 1, ply + 1);
                    undo_move(mv, to_move, u);
                    if (val > best_q) best_q = val;
                    if (val > alpha) alpha = val;
                    if (alpha >= beta) { ++cutoffs; break; }
                }
                return best_q;
            }
            int64_t stand_pat = leaf_eval(to_move);
            if (stand_pat >= beta) { ++cutoffs; return stand_pat; }
            if (stand_pat > alpha) alpha = stand_pat;

            std::vector<Move> legal;
            xq_generate_legal(board, to_move, legal);
            struct Cap { int sc; Move m; };
            std::vector<Cap> caps;
            for (const auto& mv : legal) {
                int ti = mv.c * 9 + mv.d;
                int8_t vic = board[ti];
                if (!vic) continue;
                int fi = mv.a * 9 + mv.b;
                int8_t pc = board[fi];
                int vv = XQ_VALS[std::abs(vic)], va = XQ_VALS[std::abs(pc)];
                if (vv < va) {
                    board[fi] = 0; board[ti] = pc;
                    int e_rec = xq_min_attacker(board, mv.c, mv.d, -to_move);
                    int o_def = e_rec ? xq_min_attacker(board, mv.c, mv.d, to_move, ti) : 0;
                    board[fi] = pc; board[ti] = vic;
                    int loss = (e_rec && !o_def) ? va : (e_rec ? std::max(0, va - e_rec) : 0);
                    if (vv - loss < 0) continue;
                }
                caps.push_back({10 * vv - va, mv});
            }
            std::sort(caps.begin(), caps.end(), [](const Cap& x, const Cap& y) {
                return x.sc != y.sc ? x.sc > y.sc : x.m < y.m;
            });
            int64_t best_q = stand_pat;
            int lim = std::min(6, static_cast<int>(caps.size()));
            for (int i = 0; i < lim; ++i) {
                Undo u = do_move(caps[i].m, to_move);
                int64_t val = -quiesce(-to_move, -beta, -alpha, q_depth + 1, ply + 1);
                undo_move(caps[i].m, to_move, u);
                if (val > best_q) best_q = val;
                if (val > alpha) alpha = val;
                if (alpha >= beta) { ++cutoffs; break; }
            }
            return best_q;
        }

        if (game_id == GAME_GOMOKU) {
            if (cn_count_winning_cells(board, 15, 5, to_move) >= 1) return WIN_SCORE - ply - 1;
            int forced_idx = -1;
            int e_cnt = cn_count_winning_cells(board, 15, 5, -to_move, &forced_idx);
            if (e_cnt >= 2) return -(WIN_SCORE - ply - 2);
            if (e_cnt == 1 && forced_idx >= 0) {
                Move fm{static_cast<int16_t>(forced_idx / 15), static_cast<int16_t>(forced_idx % 15), 0, 0};
                Undo u = do_move(fm, to_move);
                int64_t val = -quiesce(-to_move, -beta, -alpha, q_depth + 1, ply + 1);
                undo_move(fm, to_move, u);
                return val;
            }
            // e_cnt == 0: Exact 3-ply Mate Theorem (unblocked Live-Four / Double-Four creation wins in 3 plies)
            // plus bounded offensive Continuous-Four (VCF) extension for q_depth <= 3.
            struct VcfCand { int atk; Move m; };
            std::vector<VcfCand> vcf_moves;
            for (int i = 0; i < 225; ++i) {
                if (board[i] != 0) continue;
                int r = i / 15, c = i % 15;
                if (!cn_has_near_player_stone(board, r, c, to_move)) continue;
                int atk = cn_point_score(board, 15, 5, r, c, to_move);
                if (atk >= CN_GAPPED_FOUR) {
                    int wc = cn_count_local_winning_cells_after(board, r, c, to_move);
                    if (wc >= 2) return WIN_SCORE - ply - 3;
                    if (wc == 1 && q_depth <= 3) {
                        vcf_moves.push_back({atk, Move{static_cast<int16_t>(r), static_cast<int16_t>(c), 0, 0}});
                    }
                }
            }
            int64_t best_q = leaf_eval(to_move, true);
            if (best_q >= beta) { ++cutoffs; return best_q; }
            if (best_q > alpha) alpha = best_q;
            if (!vcf_moves.empty()) {
                std::sort(vcf_moves.begin(), vcf_moves.end(), [](const VcfCand& x, const VcfCand& y) {
                    return x.atk != y.atk ? x.atk > y.atk : x.m < y.m;
                });
                int lim = std::min(3, static_cast<int>(vcf_moves.size()));
                for (int k = 0; k < lim; ++k) {
                    Undo u = do_move(vcf_moves[k].m, to_move);
                    int64_t val = -quiesce(-to_move, -beta, -alpha, q_depth + 1, ply + 1);
                    undo_move(vcf_moves[k].m, to_move, u);
                    if (val > best_q) best_q = val;
                    if (val > alpha) alpha = val;
                    if (alpha >= beta) { ++cutoffs; break; }
                }
            }
            return best_q;
        }
        return leaf_eval(to_move);
    }

    void ordered_moves(int to_move, const Move* tt_mv, int ply, std::vector<Move>& cands) {
        if (game_id == GAME_XIANGQI) {
            xq_generate_candidates(board, to_move, max_candidates, cands, halfmove_clock, max_halfmoves);
        } else {
            cn_generate_candidates(board, size, connect, to_move, max_candidates, radius, cands);
        }
        if (pvs && ply < 128) {
            for (int k = 1; k >= 0; --k) {
                Move km = killers[ply][k];
                if (km.a != -1) {
                    auto it = std::find(cands.begin(), cands.end(), km);
                    if (it != cands.end() && (!tt_mv || *it != *tt_mv)) {
                        cands.erase(it);
                        cands.insert(cands.begin(), km);
                    }
                }
            }
        }
        if (tt_mv) {
            auto it = std::find(cands.begin(), cands.end(), *tt_mv);
            if (it != cands.end()) {
                cands.erase(it);
                cands.insert(cands.begin(), *tt_mv);
            }
        }
    }

    int64_t search(int to_move, int remaining, int64_t alpha, int64_t beta, int ply) {
        if (remaining == 0 && quiescence) return quiesce(to_move, alpha, beta, 0, ply);

        ++nodes;
        check_time();
        int out = outcome(to_move);
        if (out != 99) return out == 0 ? 0 : out * to_move * (WIN_SCORE + remaining);
        if (remaining == 0) return leaf_eval(to_move);

        int64_t orig_alpha = alpha;
        TTEntry& te = tt[zobrist & TT_MASK];
        bool has_tt_mv = false;
        Move tt_mv{};
        if (te.key == zobrist && te.depth >= 0) {
            tt_mv = te.best_move;
            has_tt_mv = true;
            if (te.depth >= remaining && (game_id != GAME_XIANGQI || halfmove_clock < max_halfmoves - 10)) {
                if (!alpha_beta) {
                    if (te.flag == TT_EXACT) return te.value;
                } else {
                    if (te.flag == TT_EXACT) return te.value;
                    if (te.flag == TT_LOWER) alpha = std::max(alpha, te.value);
                    else if (te.flag == TT_UPPER) beta = std::min(beta, te.value);
                    if (alpha >= beta) { ++cutoffs; return te.value; }
                }
            }
        }

        std::vector<Move> cands;
        ordered_moves(to_move, has_tt_mv ? &tt_mv : nullptr, ply, cands);
        if (cands.empty()) return leaf_eval(to_move);

        int64_t best = -WIN_SCORE * 2;
        Move best_mv = cands[0];

        for (size_t idx = 0; idx < cands.size(); ++idx) {
            const Move& mv = cands[idx];
            bool quiet = (game_id != GAME_XIANGQI) || (board[mv.c * 9 + mv.d] == 0);
            Undo u = do_move(mv, to_move);
            int64_t val;
            if (alpha_beta && pvs && idx > 0 && alpha > -WIN_SCORE * 3 / 2) {
                val = -search(-to_move, remaining - 1, -alpha - 1, -alpha, ply + 1);
                if (val > alpha && val < beta)
                    val = -search(-to_move, remaining - 1, -beta, -alpha, ply + 1);
            } else if (alpha_beta) {
                val = -search(-to_move, remaining - 1, -beta, -alpha, ply + 1);
            } else {
                val = -search(-to_move, remaining - 1, -WIN_SCORE * 2, WIN_SCORE * 2, ply + 1);
            }
            undo_move(mv, to_move, u);

            if (val > best) {
                best = val;
                best_mv = mv;
            }
            if (alpha_beta) {
                if (val > alpha) alpha = val;
                if (alpha >= beta) {
                    ++cutoffs;
                    if (pvs && quiet && ply < 128 && killers[ply][0] != mv) {
                        killers[ply][1] = killers[ply][0];
                        killers[ply][0] = mv;
                    }
                    break;
                }
            }
        }

        uint8_t flag = TT_EXACT;
        if (alpha_beta) {
            if (best <= orig_alpha) flag = TT_UPPER;
            else if (best >= beta) flag = TT_LOWER;
        }
        te = TTEntry{zobrist, best, best_mv, static_cast<int16_t>(remaining), flag};
        return best;
    }
};

} // namespace

EXPORT_API int cpp_load_nnue(int game_id, const char* path) {
    return load_nnue_internal(game_id, path) ? 1 : 0;
}

EXPORT_API void cpp_clear_nnue_cache() {
    for (int i = 0; i < 3; ++i) {
        g_nnue[i].loaded = false;
        g_nnue[i].loaded_path.clear();
        g_nnue[i].has_mtime = false;
    }
}

EXPORT_API float cpp_eval_nnue(int game_id, const int8_t* board, int to_move) {
    return eval_nnue_board(game_id, board, to_move);
}

EXPORT_API float cpp_eval_nnue_raw(int game_id, const int8_t* board, int to_move) {
    return eval_nnue_board_raw(game_id, board, to_move);
}

EXPORT_API uint64_t cpp_compute_zobrist(int game_id, const int8_t* board_in, int to_move) {
    int board_len = (game_id == GAME_TTT) ? 9 : (game_id == GAME_GOMOKU ? 225 : 90);
    uint64_t z = 0;
    for (int i = 0; i < board_len; ++i) {
        if (game_id != GAME_XIANGQI) {
            if (board_in[i] != 0) z ^= ZOB.cn_piece[board_in[i] == 1 ? 0 : 1][i];
        } else if (board_in[i] != 0) {
            z ^= ZOB.xq_piece[board_in[i] + 7][i];
        }
    }
    if (to_move == -1) {
        z ^= (game_id != GAME_XIANGQI) ? ZOB.cn_turn : ZOB.xq_turn;
    }
    return z;
}

EXPORT_API int cpp_pvs_search(
    int game_id,
    const int8_t* board_in,
    int to_move,
    const int* last_move_in, // 4 ints, or nullptr
    int halfmove_clock,
    int max_halfmoves,
    const uint64_t* history_in,
    int history_len,
    int max_depth,
    int max_candidates,
    int radius,
    int alpha_beta,
    int pvs,
    int quiescence,
    int iterative_deepening,
    int eval_mode,
    double timeout_seconds,
    int* out_cand_moves,     // capacity 256 * 4
    int64_t* out_cand_scores,// capacity 256
    int* out_num_cands,
    int64_t* out_nodes,
    int64_t* out_cutoffs,
    int* out_completed_depth
) {
    SearchCtx ctx;
    ctx.game_id = game_id;
    ctx.size = (game_id == GAME_TTT) ? 3 : (game_id == GAME_GOMOKU ? 15 : 9);
    ctx.connect = (game_id == GAME_TTT) ? 3 : 5;
    ctx.max_candidates = max_candidates;
    ctx.radius = radius;
    ctx.max_halfmoves = max_halfmoves > 0 ? max_halfmoves : 120;
    ctx.alpha_beta = alpha_beta != 0;
    ctx.pvs = pvs != 0;
    ctx.quiescence = quiescence != 0;
    ctx.eval_mode = eval_mode;
    ctx.halfmove_clock = halfmove_clock;

    for (int p = 0; p < 128; ++p) {
        ctx.killers[p][0] = Move{-1, -1, -1, -1};
        ctx.killers[p][1] = Move{-1, -1, -1, -1};
    }

    int board_len = (game_id == GAME_TTT) ? 9 : (game_id == GAME_GOMOKU ? 225 : 90);
    ctx.empty_count = 0;
    ctx.zobrist = 0;
    for (int i = 0; i < board_len; ++i) {
        ctx.board[i] = board_in[i];
        if (game_id != GAME_XIANGQI) {
            if (board_in[i] == 0) ++ctx.empty_count;
            else ctx.zobrist ^= ZOB.cn_piece[board_in[i] == 1 ? 0 : 1][i];
        } else if (board_in[i] != 0) {
            ctx.zobrist ^= ZOB.xq_piece[board_in[i] + 7][i];
        }
    }
    if (to_move == -1) {
        ctx.zobrist ^= (game_id != GAME_XIANGQI) ? ZOB.cn_turn : ZOB.xq_turn;
    }
    if (last_move_in) {
        ctx.has_last = true;
        ctx.last_move = Move{
            static_cast<int16_t>(last_move_in[0]),
            static_cast<int16_t>(last_move_in[1]),
            static_cast<int16_t>(last_move_in[2]),
            static_cast<int16_t>(last_move_in[3])
        };
    }
    if (game_id == GAME_XIANGQI && history_in && history_len > 0 && history_in[history_len - 1] == ctx.zobrist) {
        ctx.history.assign(history_in, history_in + history_len);
    } else if (game_id == GAME_XIANGQI) {
        ctx.history.push_back(ctx.zobrist);
    }

    ctx.init_root_accumulator();

    auto now = std::chrono::steady_clock::now();
    auto budget_ms = static_cast<int64_t>(timeout_seconds * 850.0);
    ctx.deadline = now + std::chrono::milliseconds(std::max<int64_t>(10, budget_ms));

    std::vector<Move> root_moves;
    ctx.ordered_moves(to_move, nullptr, 0, root_moves);
    if (root_moves.empty()) return 0;

    std::vector<std::pair<int64_t, Move>> best_scored;
    int completed_d = 1;
    int start_d = iterative_deepening ? 1 : max_depth;

    for (int d = start_d; d <= max_depth; ++d) {
        if (d > 1 && std::chrono::steady_clock::now() >= ctx.deadline) break;
        ctx.can_abort = (d > 1);
        std::vector<std::pair<int64_t, Move>> cur_scored;
        cur_scored.reserve(root_moves.size());
        int64_t root_alpha = -WIN_SCORE * 2;
        bool aborted = false;

        try {
            for (size_t idx = 0; idx < root_moves.size(); ++idx) {
                const Move& mv = root_moves[idx];
                auto u = ctx.do_move(mv, to_move);
                int64_t val;
                if (ctx.pvs && ctx.alpha_beta && idx > 0 && root_alpha > -WIN_SCORE * 3 / 2) {
                    int64_t asp = (game_id == GAME_XIANGQI) ? 60 : 0;
                    val = -ctx.search(-to_move, d - 1, -root_alpha - 1, -root_alpha + asp, 1);
                    if (val > root_alpha)
                        val = -ctx.search(-to_move, d - 1, -WIN_SCORE * 2, -root_alpha, 1);
                    else if (asp == 0)
                        val = std::min(val, root_alpha - 1);
                } else {
                    val = -ctx.search(-to_move, d - 1, -WIN_SCORE * 2, WIN_SCORE * 2, 1);
                }
                ctx.undo_move(mv, to_move, u);
                if (val > root_alpha) root_alpha = val;
                cur_scored.push_back({val, mv});
            }
        } catch (const SearchAborted&) {
            aborted = true;
        }

        if (aborted && !best_scored.empty()) break;
        best_scored = std::move(cur_scored);
        completed_d = d;

        // Put PV move first for next depth iteration
        auto best_it = std::max_element(best_scored.begin(), best_scored.end(),
            [](const auto& x, const auto& y) { return x.first < y.first; });
        if (best_it != best_scored.end()) {
            Move pv = best_it->second;
            auto rm_it = std::find(root_moves.begin(), root_moves.end(), pv);
            if (rm_it != root_moves.end()) {
                root_moves.erase(rm_it);
                root_moves.insert(root_moves.begin(), pv);
            }
        }
    }

    int n_out = std::min<int>(256, static_cast<int>(best_scored.size()));
    for (int i = 0; i < n_out; ++i) {
        out_cand_moves[i * 4 + 0] = best_scored[i].second.a;
        out_cand_moves[i * 4 + 1] = best_scored[i].second.b;
        out_cand_moves[i * 4 + 2] = best_scored[i].second.c;
        out_cand_moves[i * 4 + 3] = best_scored[i].second.d;
        out_cand_scores[i] = best_scored[i].first;
    }
    *out_num_cands = n_out;
    *out_nodes = ctx.nodes;
    *out_cutoffs = ctx.cutoffs;
    *out_completed_depth = completed_d;
    return 1;
}
