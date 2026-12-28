#pragma once

// Device/host speculative verification tree descriptor (M <= 16 nodes, depth <= 7) and
// Heavy-Child-Last DFS checkpoint scheduler.
//
// Theorem (3-checkpoint sufficiency): Under max-checkpoint-child-last DFS, the minimum number of
// nodes in a tree requiring k simultaneous checkpoints satisfies f(0) = 1, f(k) >= 1 + 2*f(k-1),
// giving f(1) = 3, f(2) = 7, f(3) = 15, f(4) = 31. Therefore every tree with <= 30 nodes
// (including every M <= 16 or M <= 24 tree) is guaranteed to execute with <= 3 GDN state
// checkpoints in SMEM while reading GDN recurrent state from DRAM only once.

#include <cstdint>

#if defined(__CUDACC__)
#define QW_HD __host__ __device__
#else
#define QW_HD
#endif

namespace chonkengine::kernels {

inline constexpr std::int32_t kSpecTreeMaxNodes       = 16;
inline constexpr std::int32_t kSpecTreeMaxDepth       = 8;  // depth 0 (root) .. 7 (slot 6)
inline constexpr std::int32_t kSpecTreeMaxCheckpoints = 3;  // 3 x 8 KiB = 24 KiB SMEM per CTA
inline constexpr std::int32_t kSpecTreeMaxChildren    = 8;  // max children per tree node

// Dispatch policy for B=1 lossless speculative tree verification (CHONKENGINE_SPEC_TREE=0|auto|1):
//   Off  ("0"/"off") : disabled (always use linear SPEC_CONF path)
//   Auto ("auto")    : tree on greedy/low-temp (temp <= 0.35) or confident PromptLookup (>=3 toks);
//                      keeps linear SPEC_CONF on high-temp free prose where single-draw Leviathan
//                      beats extra MoE unique-expert DRAM reads (+5 tok/s measured on B=1 prose).
//   All  ("1"/"all") : always use adaptive tree on B=1 (all temperatures).
enum class SpecTreeMode : std::uint8_t {
    Off  = 0,
    Auto = 1,
    All  = 2,
};

inline constexpr float kSpecTreeAutoMaxTemp = 0.35f;

// 0-KL q_0 distribution-stat thresholds for dynamic B=1 speculative tree topology selection
// and confidence-gated MTP early exit. All decisions depend strictly on fixed proposal
// distribution statistics (top1_prob, top2_prob, top1_id, top2_id), NEVER on sampled draws.
struct SpecTreeGateConfig {
    float tree4_min_top2_prob   = 0.16f;
    float tree4_max_top1_prob   = 0.72f;
    float tree56_min_top2_prob  = 0.22f;
    float tree56_max_top1_prob  = 0.78f;
    float tree7_min_top2_prob   = 0.26f;
    float early_exit_min_reach  = 0.22f;
};

// Context-calibrated OPT-Tree / DySpec break-even thresholds (0.0000 KL):
// At 215K-1M context, DSA indexer+KV base latency V0 increases while extra tree nodes share
// indexer K reads, lowering the marginal cost ratio c_node / V0 and expanding profitable tree width.
QW_HD inline SpecTreeGateConfig spec_tree_gate_for_context(
    std::int32_t max_keys, float base_early_exit_reach = 0.22f) noexcept {
    SpecTreeGateConfig cfg{};
    cfg.early_exit_min_reach = base_early_exit_reach;
    if (max_keys >= 262144) {
        cfg.early_exit_min_reach = base_early_exit_reach * 0.65f;
        cfg.tree4_min_top2_prob  = 0.10f;
        cfg.tree4_max_top1_prob  = 0.78f;
        cfg.tree56_min_top2_prob = 0.15f;
        cfg.tree56_max_top1_prob = 0.84f;
        cfg.tree7_min_top2_prob  = 0.20f;
    } else if (max_keys >= 65536) {
        cfg.early_exit_min_reach = base_early_exit_reach * 0.78f;
        cfg.tree4_min_top2_prob  = 0.12f;
        cfg.tree4_max_top1_prob  = 0.72f;
        cfg.tree56_min_top2_prob = 0.18f;
        cfg.tree56_max_top1_prob = 0.80f;
        cfg.tree7_min_top2_prob  = 0.23f;
    }
    return cfg;
}

// Selects lossless B=1 tree size M from Pass-0 distribution statistics `q_0`:
//   0 : keep linear drafting (Lin-1..Lin-5)
//   4 : Tree-4 (2+1) [root, a1->a2, b1] — hits T<=4 screened head & saves Pass 2!
//   5 : Tree-5 (2+2) [root, a1->a2, b1->b2]
//   6 : Tree-6 (3+2) [root, a1->a2->a3, b1->b2]
//   7 : Tree-7 (3+3) [root, a1->a2->a3, b1->b2->b3]
QW_HD inline std::int32_t spec_tree_select_width_from_q0(
    SpecTreeMode mode, float top1_prob, float top2_prob, std::int32_t max_depth,
    std::int32_t max_nodes_allowed, bool ids_valid, bool screened_t5_plus,
    const SpecTreeGateConfig& cfg = SpecTreeGateConfig{}) noexcept {
    if (mode == SpecTreeMode::Off || !ids_valid || max_depth < 2 || max_nodes_allowed < 4) {
        return 0;
    }
    const bool all_mode = (mode == SpecTreeMode::All);
    const float t7_p2   = all_mode ? 0.20f : cfg.tree7_min_top2_prob;
    const float t56_p2  = all_mode ? 0.14f : cfg.tree56_min_top2_prob;
    const float t56_p1  = all_mode ? 0.90f : cfg.tree56_max_top1_prob;
    const float t4_p2   = all_mode ? 0.08f : cfg.tree4_min_top2_prob;
    const float t4_p1   = all_mode ? 0.92f : cfg.tree4_max_top1_prob;

    if (screened_t5_plus && top2_prob >= t7_p2 && top1_prob <= t56_p1 && max_depth >= 3 &&
        max_nodes_allowed >= 7) {
        return 7;
    }
    if (screened_t5_plus && top2_prob >= t56_p2 && top1_prob <= t56_p1) {
        if (max_depth >= 3 && max_nodes_allowed >= 6) return 6;
        if (max_nodes_allowed >= 5) return 5;
    }
    if (top2_prob >= t4_p2 && top1_prob <= t4_p1 && max_nodes_allowed >= 4) {
        return 4;
    }
    return 0;
}

QW_HD inline bool spec_tree_should_dispatch(SpecTreeMode mode, float temperature,
                                            bool lookup_confident, std::int32_t lookup_count,
                                            float auto_max_temp = kSpecTreeAutoMaxTemp) noexcept {
    if (mode == SpecTreeMode::Off) return false;
    if (mode == SpecTreeMode::All) return true;
    return (temperature <= auto_max_temp) || (lookup_confident && lookup_count >= 3);
}

// Per-sequence speculative tree descriptor.
// Invariant: node 0 is the committed anchor (parent[0] = -1, depth[0] = 0). Every node u in
// [1, num_nodes) satisfies 0 <= parent[u] < u and 1 <= depth[u] < kSpecTreeMaxDepth.
struct alignas(16) SpecTreeDesc {
    std::int32_t num_nodes   = 1;
    std::int32_t max_depth   = 0;
    std::int32_t active_slot = 0;
    std::int32_t pos0        = 0;

    std::int32_t tokens[kSpecTreeMaxNodes]       = {};
    std::int32_t parent[kSpecTreeMaxNodes]       = {};
    std::int32_t depth[kSpecTreeMaxNodes]        = {};
    std::int32_t num_children[kSpecTreeMaxNodes] = {};
    std::int32_t children[kSpecTreeMaxNodes][kSpecTreeMaxChildren] = {};

    // 0: child drawn sequentially without replacement from node u's DFlash2 DraftDistribution.
    // 1: deterministic point-mass proposal (PromptLookup or greedy).
    std::uint8_t child_is_point_mass[kSpecTreeMaxNodes][kSpecTreeMaxChildren] = {};

    // Index into device `node_dists[kSpecTreeMaxNodes]` for node u's DFlash2 DraftDistribution
    // (-1 if node u has no DFlash2 distribution, e.g. newly grafted lookup node).
    std::int8_t dist_slot[kSpecTreeMaxNodes] = {};

    // ancestors[u][d] = node index of u's ancestor at depth d (0 <= d <= depth[u]).
    // ancestors[u][0] == 0 and ancestors[u][depth[u]] == u.
    std::int8_t ancestors[kSpecTreeMaxNodes][kSpecTreeMaxDepth] = {};

    // Non-recursive DFS execution schedule for 1-DRAM-load GDN recurrent tree evaluation:
    //   step s in [0, num_nodes):
    //     1. if dfs_load_slot[s] >= 0: state <- ckpt[dfs_load_slot[s]]
    //     2. advance GDN state with node u = dfs_order[s]; write output[u] & records[u]
    //     3. if dfs_save_slot[s] >= 0: ckpt[dfs_save_slot[s]] <- state
    std::int8_t dfs_order[kSpecTreeMaxNodes]     = {};
    std::int8_t dfs_load_slot[kSpecTreeMaxNodes] = {};
    std::int8_t dfs_save_slot[kSpecTreeMaxNodes] = {};

    // Diagnostic / host bucket-selection estimates populated by dflash_select_tree:
    // expected_gain[m] = cumulative expected accepted draft tokens (excluding bonus) using
    // tree prefix [0..m] (i.e. M = m + 1 nodes).
    float expected_gain[kSpecTreeMaxNodes] = {};
    std::int32_t linear_depth              = 0;  // depth of node 0's child-0 spine
};

// Winning path emitted by step_tree_verify_accept and consumed by background folds & tap gather.
struct alignas(16) SpecTreeCommit {
    std::int32_t count                   = 1;  // L = accepted_drafts + 1 in [1, 8]
    std::int32_t active_slot             = 0;
    std::int32_t pos0                    = 0;
    std::int32_t pad                     = 0;
    std::int32_t path[kSpecTreeMaxDepth] = {};  // path[0] = 0, path[1..L-1] = accepted tree nodes
};

// Initializes a trivial single-node (root-only) tree.
QW_HD inline void spec_tree_init_root(SpecTreeDesc& t, std::int32_t root_token) {
    t.num_nodes   = 1;
    t.max_depth   = 0;
    t.active_slot = 0;
    t.pos0        = 0;
    for (int i = 0; i < kSpecTreeMaxNodes; ++i) {
        t.tokens[i]        = root_token;
        t.parent[i]        = (i == 0) ? -1 : 0;
        t.depth[i]         = 0;
        t.num_children[i]  = 0;
        t.dfs_order[i]     = 0;
        t.dfs_load_slot[i] = -1;
        t.dfs_save_slot[i] = -1;
        t.dist_slot[i]     = -1;
        t.expected_gain[i] = 0.0f;
        for (int c = 0; c < kSpecTreeMaxChildren; ++c) {
            t.children[i][c]            = 0;
            t.child_is_point_mass[i][c] = 0;
        }
        for (int d = 0; d < kSpecTreeMaxDepth; ++d) {
            t.ancestors[i][d] = 0;
        }
    }
    t.linear_depth = 0;
}

// Recomputes depth, max_depth, ancestors[][], linear_depth, and optimal <=3-checkpoint DFS
// schedule from `num_nodes`, `parent[]`, `num_children[]`, and `children[][]`.
// Returns peak checkpoints required (guaranteed <= kSpecTreeMaxCheckpoints for num_nodes <= 16).
QW_HD inline int spec_tree_finalize(SpecTreeDesc& t) {
    int n = t.num_nodes;
    if (n < 1) n = 1;
    if (n > kSpecTreeMaxNodes) n = kSpecTreeMaxNodes;
    t.num_nodes = n;

    t.parent[0] = -1;
    t.depth[0]  = 0;
    for (int d = 0; d < kSpecTreeMaxDepth; ++d) t.ancestors[0][d] = 0;

    int max_d = 0;
    for (int u = 1; u < n; ++u) {
        int p = t.parent[u];
        if (p < 0 || p >= u) p = 0;
        t.parent[u] = p;
        int d       = t.depth[p] + 1;
        if (d >= kSpecTreeMaxDepth) d = kSpecTreeMaxDepth - 1;
        t.depth[u] = d;
        if (d > max_d) max_d = d;
        for (int k = 0; k < d; ++k) t.ancestors[u][k] = t.ancestors[p][k];
        t.ancestors[u][d] = static_cast<std::int8_t>(u);
        for (int k = d + 1; k < kSpecTreeMaxDepth; ++k) t.ancestors[u][k] = 0;
    }
    for (int u = n; u < kSpecTreeMaxNodes; ++u) {
        t.parent[u]       = 0;
        t.depth[u]        = 0;
        t.num_children[u] = 0;
        for (int k = 0; k < kSpecTreeMaxDepth; ++k) t.ancestors[u][k] = 0;
    }
    t.max_depth = max_d;

    // Linear spine depth (following child[0]).
    int lin = 0;
    int cur = 0;
    while (t.num_children[cur] > 0 && lin < kSpecTreeMaxDepth - 1) {
        int nxt = t.children[cur][0];
        if (nxt <= cur || nxt >= n) break;
        cur = nxt;
        ++lin;
    }
    t.linear_depth = lin;

    // Bottom-up Heavy-Child-Last (max ckpt_need, tie-break by subtree size) computation.
    int sub_size[kSpecTreeMaxNodes];
    int ckpt_need[kSpecTreeMaxNodes];
    int heavy_idx[kSpecTreeMaxNodes];  // index in children[u] to visit LAST
    for (int u = n - 1; u >= 0; --u) {
        const int r = t.num_children[u];
        int sz      = 1;
        int best_i  = 0;
        for (int i = 0; i < r; ++i) {
            const int ch = t.children[u][i];
            sz += sub_size[ch];
            if (i > 0) {
                const int bch = t.children[u][best_i];
                if (ckpt_need[ch] > ckpt_need[bch] ||
                    (ckpt_need[ch] == ckpt_need[bch] && sub_size[ch] > sub_size[bch])) {
                    best_i = i;
                }
            }
        }
        sub_size[u]  = sz;
        heavy_idx[u] = best_i;
        if (r == 0) {
            ckpt_need[u] = 0;
        } else if (r == 1) {
            ckpt_need[u] = ckpt_need[t.children[u][0]];
        } else {
            int max_other = 0;
            for (int i = 0; i < r; ++i) {
                if (i == best_i) continue;
                const int cn = ckpt_need[t.children[u][i]];
                if (cn > max_other) max_other = cn;
            }
            const int heavy_cn = ckpt_need[t.children[u][best_i]];
            const int with_own = 1 + max_other;
            ckpt_need[u]       = (heavy_cn > with_own) ? heavy_cn : with_own;
        }
    }

    // Iterative DFS emitting (dfs_order, dfs_load_slot, dfs_save_slot).
    struct Frame {
        int node;
        int num_ch;
        int next_idx;
        int saved_slot;
        int ord_ch[kSpecTreeMaxChildren];
    };
    Frame stack[kSpecTreeMaxDepth + 2];
    int sp = 0;

    unsigned free_mask = (1u << kSpecTreeMaxCheckpoints) - 1u;  // bits 0..2 set
    int peak_used      = 0;
    int step           = 0;

    auto push_visit = [&](int u, int load_slot) {
        t.dfs_order[step]     = static_cast<std::int8_t>(u);
        t.dfs_load_slot[step] = static_cast<std::int8_t>(load_slot);

        const int r = t.num_children[u];
        int save_slot = -1;
        if (r >= 2) {
            // Allocate lowest free checkpoint slot.
            for (int s = 0; s < kSpecTreeMaxCheckpoints; ++s) {
                if (free_mask & (1u << s)) {
                    save_slot = s;
                    free_mask &= ~(1u << s);
                    break;
                }
            }
            int used = 0;
            for (int s = 0; s < kSpecTreeMaxCheckpoints; ++s) {
                if (!(free_mask & (1u << s))) ++used;
            }
            if (used > peak_used) peak_used = used;
        }
        t.dfs_save_slot[step] = static_cast<std::int8_t>(save_slot);
        ++step;

        if (r > 0) {
            Frame& f     = stack[sp++];
            f.node       = u;
            f.num_ch     = r;
            f.next_idx   = 0;
            f.saved_slot = save_slot;
            // Place heavy_idx[u] LAST so f.saved_slot is freed before descending into it.
            int out_i = 0;
            const int hi = heavy_idx[u];
            for (int i = 0; i < r; ++i) {
                if (i == hi) continue;
                f.ord_ch[out_i++] = t.children[u][i];
            }
            f.ord_ch[out_i] = t.children[u][hi];
        }
    };

    push_visit(0, -1);
    while (sp > 0) {
        Frame& top = stack[sp - 1];
        if (top.next_idx >= top.num_ch) {
            --sp;
            continue;
        }
        const int idx   = top.next_idx++;
        const int child = top.ord_ch[idx];
        // Child 0 continues directly from register state (no load); children >= 1 restore saved_slot.
        const int load_slot = (idx == 0) ? -1 : top.saved_slot;
        const bool is_last  = (idx == top.num_ch - 1);
        if (is_last && top.saved_slot >= 0) {
            // Free parent's slot immediately (loaded at start of child's step before any save).
            free_mask |= (1u << top.saved_slot);
            top.saved_slot = -1;
        }
        push_visit(child, load_slot);
    }

    for (int s = step; s < kSpecTreeMaxNodes; ++s) {
        t.dfs_order[s]     = 0;
        t.dfs_load_slot[s] = -1;
        t.dfs_save_slot[s] = -1;
    }
    return peak_used;
}

// Truncates a priority-ordered tree to its leading `max_nodes` prefix [0, min(num_nodes, max_nodes))
// and rebuilds its finalized DFS schedule.
QW_HD inline SpecTreeDesc spec_tree_truncate(const SpecTreeDesc& src, std::int32_t max_nodes) {
    SpecTreeDesc dst = src;
    int n            = src.num_nodes;
    if (max_nodes < 1) max_nodes = 1;
    if (max_nodes > kSpecTreeMaxNodes) max_nodes = kSpecTreeMaxNodes;
    if (n > max_nodes) n = max_nodes;
    dst.num_nodes = n;
    for (int u = 0; u < n; ++u) {
        int w = 0;
        for (int i = 0; i < src.num_children[u]; ++i) {
            const int ch = src.children[u][i];
            if (ch > u && ch < n) {
                dst.children[u][w]            = ch;
                dst.child_is_point_mass[u][w] = src.child_is_point_mass[u][i];
                ++w;
            }
        }
        dst.num_children[u] = w;
        for (int i = w; i < kSpecTreeMaxChildren; ++i) {
            dst.children[u][i]            = 0;
            dst.child_is_point_mass[u][i] = 0;
        }
    }
    for (int u = n; u < kSpecTreeMaxNodes; ++u) {
        dst.num_children[u] = 0;
        dst.tokens[u]       = src.tokens[0];
    }
    spec_tree_finalize(dst);
    return dst;
}

// Builds a purely linear chain tree [anchor, d_0, d_1, ..., d_{k-1}] (point-mass or stochastic).
// Sets dist_slot[i] = i for non-leaf nodes when !point_mass so grafted lookup chains preserve
// exact SpecInfer verification against slot_tree_dists[0..k-1].
QW_HD inline SpecTreeDesc spec_tree_make_linear(std::int32_t anchor, const std::int32_t* drafts,
                                                std::int32_t draft_count, bool point_mass) {
    SpecTreeDesc t;
    spec_tree_init_root(t, anchor);
    int k = draft_count;
    if (k < 0) k = 0;
    if (k > kSpecTreeMaxDepth - 1) k = kSpecTreeMaxDepth - 1;
    for (int i = 0; i < k; ++i) {
        const int u                 = i + 1;
        t.tokens[u]                 = drafts[i];
        t.parent[u]                 = i;
        t.num_children[i]           = 1;
        t.children[i][0]            = u;
        t.child_is_point_mass[i][0] = point_mass ? 1u : 0u;
        if (!point_mass) t.dist_slot[i] = static_cast<std::int8_t>(i);
    }
    t.num_nodes = 1 + k;
    spec_tree_finalize(t);
    return t;
}

// Builds a finalized depth-1 top-2 speculative tree:
//   [0: root, 1..len_a: branch_a[0..len_a-1], len_a+1..len_a+len_b: branch_b[0..len_b-1]]
// Supports primary shapes M=4 (2+1), M=5 (2+2), M=6 (3+2), and M=7 (3+3) with dist_slot[u] = u
// for every non-leaf node when !point_mass (and -1 for leaves or point-mass proposals).
QW_HD inline SpecTreeDesc spec_tree_make_depth1_top2(std::int32_t root_token,
                                                     const std::int32_t* branch_a,
                                                     std::int32_t len_a,
                                                     const std::int32_t* branch_b,
                                                     std::int32_t len_b,
                                                     bool point_mass) {
    SpecTreeDesc t;
    spec_tree_init_root(t, root_token);
    if (len_a < 0) len_a = 0;
    if (len_b < 0) len_b = 0;
    if (len_a > kSpecTreeMaxDepth - 1) len_a = kSpecTreeMaxDepth - 1;
    if (len_b > kSpecTreeMaxDepth - 1) len_b = kSpecTreeMaxDepth - 1;
    if (1 + len_a + len_b > kSpecTreeMaxNodes) {
        len_b = kSpecTreeMaxNodes - 1 - len_a;
        if (len_b < 0) len_b = 0;
    }

    int next_id = 1;
    if (len_a > 0 && branch_a != nullptr) {
        int parent_u = 0;
        for (int i = 0; i < len_a; ++i) {
            const int u                      = next_id++;
            t.tokens[u]                      = branch_a[i];
            t.parent[u]                      = parent_u;
            const int ci                     = t.num_children[parent_u]++;
            t.children[parent_u][ci]         = u;
            t.child_is_point_mass[parent_u][ci] = point_mass ? 1u : 0u;
            if (!point_mass) t.dist_slot[parent_u] = static_cast<std::int8_t>(parent_u);
            parent_u = u;
        }
    }
    if (len_b > 0 && branch_b != nullptr) {
        int parent_u = 0;
        for (int i = 0; i < len_b; ++i) {
            const int u                      = next_id++;
            t.tokens[u]                      = branch_b[i];
            t.parent[u]                      = parent_u;
            const int ci                     = t.num_children[parent_u]++;
            t.children[parent_u][ci]         = u;
            t.child_is_point_mass[parent_u][ci] = point_mass ? 1u : 0u;
            if (!point_mass) t.dist_slot[parent_u] = static_cast<std::int8_t>(parent_u);
            parent_u = u;
        }
    }
    t.num_nodes = next_id;
    spec_tree_finalize(t);
    return t;
}

// Builds the DSA-only tree visibility descriptor for parallel T=2 MTP branch drafting at
// `branch_depth` >= 1 (Pass 1: [a1, b1] at [d0+1, d0+2]; Pass 2: [a2, b2] at [d0+3, d0+4]):
//   - History keys [0..d0] (< pos0 = d0 + 1) are visible to both branches.
//   - Row 0 (branch A) sees only even temporary slots {0, 2, ...} = {d0+1, d0+3, ...}.
//   - Row 1 (branch B) sees only odd  temporary slots {1, 3, ...} = {d0+2, d0+4, ...}.
// Consumed only by DSA attention/indexer (MTP has no GDP layers); do not pass to spec_tree_finalize.
QW_HD inline SpecTreeDesc spec_tree_make_mtp_dual_branch(std::int32_t d0,
                                                         std::int32_t branch_depth) {
    SpecTreeDesc t;
    spec_tree_init_root(t, 0);
    if (branch_depth < 1) branch_depth = 1;
    if (branch_depth > kSpecTreeMaxDepth) branch_depth = kSpecTreeMaxDepth;
    if (branch_depth * 2 > kSpecTreeMaxNodes) branch_depth = kSpecTreeMaxNodes / 2;
    t.pos0      = d0 + 1;
    t.num_nodes = branch_depth * 2;
    t.max_depth = branch_depth - 1;
    t.depth[0]  = branch_depth - 1;
    t.depth[1]  = branch_depth - 1;
    for (int j = 0; j < branch_depth; ++j) {
        t.ancestors[0][j] = static_cast<std::int8_t>(2 * j);
        t.ancestors[1][j] = static_cast<std::int8_t>(2 * j + 1);
    }
    return t;
}

// Grafts a PromptLookup chain onto an existing priority-ordered SpecTreeDesc (host helper).
// Reuses any matching prefix nodes in the tree; for the remaining suffix, adds deterministic
// point-mass edges (evicting lowest-priority leaves not on the matched path if at max_nodes).
inline void spec_tree_graft_lookup(SpecTreeDesc& tree, const std::int32_t* lookup_toks,
                                   std::int32_t lookup_len,
                                   std::int32_t max_nodes = kSpecTreeMaxNodes,
                                   bool protect_primary_child0 = true) {
    if (lookup_toks == nullptr || lookup_len <= 0) return;
    if (max_nodes < 1) max_nodes = 1;
    if (max_nodes > kSpecTreeMaxNodes) max_nodes = kSpecTreeMaxNodes;
    if (tree.num_nodes > max_nodes) {
        tree = spec_tree_truncate(tree, max_nodes);
    }
    int k = lookup_len;
    if (k > kSpecTreeMaxDepth - 1) k = kSpecTreeMaxDepth - 1;

    // 1. Walk existing tree along matching lookup tokens.
    int cur = 0;
    int matched = 0;
    while (matched < k && tree.depth[cur] < kSpecTreeMaxDepth - 1) {
        int found = -1;
        for (int i = 0; i < tree.num_children[cur]; ++i) {
            const int ch = tree.children[cur][i];
            if (tree.tokens[ch] == lookup_toks[matched]) {
                found = ch;
                break;
            }
        }
        if (found < 0) break;
        cur = found;
        ++matched;
    }
    if (matched >= k) return;  // entire lookup chain already in tree.
    if (tree.num_children[cur] >= kSpecTreeMaxChildren) return;

    // Protect cur and all its ancestors, node 0's primary child-0 if requested, AND every
    // stochastic child (`point_mass == 0`). Evicting a stochastic child only when it does not
    // match the deterministic lookup chain would make child survival depend on the realized
    // draw and break exact 0-KL SpecInfer without-replacement verification.
    bool protected_node[kSpecTreeMaxNodes] = {};
    {
        int x = cur;
        while (x >= 0) {
            protected_node[x] = true;
            x = tree.parent[x];
        }
        if (protect_primary_child0 && cur == 0 && tree.num_children[0] > 0) {
            const int ch0 = tree.children[0][0];
            if (ch0 > 0 && ch0 < tree.num_nodes) protected_node[ch0] = true;
        }
        for (int p = 0; p < tree.num_nodes; ++p) {
            for (int ci = 0; ci < tree.num_children[p]; ++ci) {
                if (!tree.child_is_point_mass[p][ci]) {
                    const int ch = tree.children[p][ci];
                    if (ch > 0 && ch < tree.num_nodes) protected_node[ch] = true;
                }
            }
        }
    }

    int need = k - matched;
    if (tree.depth[cur] + need >= kSpecTreeMaxDepth) {
        need = (kSpecTreeMaxDepth - 1) - tree.depth[cur];
    }
    if (need <= 0) return;

    // Evict lowest-priority removable leaves (highest index first) if needed to make room.
    bool alive[kSpecTreeMaxNodes] = {};
    for (int u = 0; u < tree.num_nodes; ++u) alive[u] = true;
    int live_count = tree.num_nodes;
    while (live_count + need > max_nodes) {
        int victim = -1;
        for (int u = tree.num_nodes - 1; u >= 1; --u) {
            if (!alive[u] || protected_node[u]) continue;
            // Must be a leaf among alive nodes and the last alive child of its parent
            // (preserves exact sequential without-replacement SpecInfer distribution).
            bool has_alive_child = false;
            for (int i = 0; i < tree.num_children[u]; ++i) {
                if (alive[tree.children[u][i]]) {
                    has_alive_child = true;
                    break;
                }
            }
            if (has_alive_child) continue;
            const int p = tree.parent[u];
            int last_alive_sibling = -1;
            for (int i = 0; i < tree.num_children[p]; ++i) {
                const int sib = tree.children[p][i];
                if (alive[sib]) last_alive_sibling = sib;
            }
            if (last_alive_sibling == u) {
                victim = u;
                break;
            }
        }
        if (victim < 0) break;
        alive[victim] = false;
        --live_count;
    }

    const int can_add = max_nodes - live_count;
    if (can_add <= 0) return;
    if (need > can_add) need = can_add;

    // Compact surviving nodes preserving relative topological order [0..live_count-1].
    int old_to_new[kSpecTreeMaxNodes];
    for (int u = 0; u < kSpecTreeMaxNodes; ++u) old_to_new[u] = -1;
    SpecTreeDesc out;
    spec_tree_init_root(out, tree.tokens[0]);
    out.active_slot = tree.active_slot;
    out.pos0        = tree.pos0;
    for (int u = 0; u < kSpecTreeMaxNodes; ++u) out.expected_gain[u] = tree.expected_gain[u];

    int next_id = 0;
    for (int u = 0; u < tree.num_nodes; ++u) {
        if (!alive[u]) continue;
        const int nu     = next_id++;
        old_to_new[u]    = nu;
        out.tokens[nu]    = tree.tokens[u];
        out.parent[nu]    = (u == 0) ? -1 : old_to_new[tree.parent[u]];
        out.dist_slot[nu] = tree.dist_slot[u];
    }
    for (int u = 0; u < tree.num_nodes; ++u) {
        if (!alive[u]) continue;
        const int nu = old_to_new[u];
        int w        = 0;
        for (int i = 0; i < tree.num_children[u]; ++i) {
            const int ch = tree.children[u][i];
            if (!alive[ch]) continue;
            out.children[nu][w]            = old_to_new[ch];
            out.child_is_point_mass[nu][w] = tree.child_is_point_mass[u][i];
            ++w;
        }
        out.num_children[nu] = w;
    }

    // Append grafted lookup chain starting from old_to_new[cur].
    int p = old_to_new[cur];
    for (int j = 0; j < need; ++j) {
        if (out.num_children[p] >= kSpecTreeMaxChildren) break;
        const int nu = next_id++;
        out.tokens[nu]                                  = lookup_toks[matched + j];
        out.parent[nu]                                  = p;
        out.dist_slot[nu]                               = -1;
        const int ci                                    = out.num_children[p]++;
        out.children[p][ci]                             = nu;
        out.child_is_point_mass[p][ci]                  = 1u;
        p                                               = nu;
    }
    out.num_nodes = next_id;
    spec_tree_finalize(out);
    tree = out;
}

}  // namespace chonkengine::kernels

#undef QW_HD
