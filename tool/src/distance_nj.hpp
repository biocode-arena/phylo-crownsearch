#pragma once
#include "alignment.hpp"
#include "models.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <omp.h>

namespace phylo {

struct TreeTopology {
    int num_taxa = 0;
    int num_nodes = 0; // 2 * num_taxa - 2 (or 1/2 for tiny N)
    // Rooted orientation from virtual root R = 2*num_taxa - 3:
    // For u != R: parent[u] is neighbor toward R, parent_len[u] is edge length (u, parent[u]).
    // For internal node u != R: child[u][0], child[u][1] are the 2 children away from R.
    // For virtual root R: child[R][0], child[R][1], child[R][2] are its 3 neighbors.
    int root = -1;
    std::vector<int> parent;
    std::vector<double> parent_len;
    std::vector<std::array<int, 3>> children;
    std::vector<int> deg; // 0 for leaves, 2 for non-root internal, 3 for virtual root
};

inline void compute_pairwise_distances(
    const Alignment& aln,
    const SubstitutionModel& model,
    std::vector<float>& D_mat,
    std::vector<float>& V_mat)
{
    const int N = aln.num_taxa;
    const int P = aln.num_patterns;
    const int S = aln.S;
    const double alpha = model.alpha;

    D_mat.assign(static_cast<size_t>(N) * N, 0.0f);
    V_mat.assign(static_cast<size_t>(N) * N, 0.0f);

    // Precompute 64-point log-spaced distance grid for exact 1D ML distance lookup
    constexpr int G = 64;
    std::array<double, G> t_grid;
    const double t_min = 0.0005;
    const double t_max = 6.0;
    const double log_ratio = std::log(t_max / t_min) / (G - 1);
    for (int g = 0; g < G; ++g) {
        t_grid[g] = t_min * std::exp(g * log_ratio);
    }

    // Average P^(k)(t_g) across 4 Gamma categories
    std::vector<float> logP_grid(G * S * S, 0.0f);
    // For DNA exact 10 symmetric pair counts:
    // 0:AA, 1:CC, 2:GG, 3:TT, 4:AC, 5:AG, 6:AT, 7:CG, 8:CT, 9:GT
    std::array<std::array<float, 10>, G> dna_logP_pair{};
    std::array<double, 10> dna_prior_pair{};

    for (int g = 0; g < G; ++g) {
        std::vector<float> Pk(4 * S * S);
        model.compute_P(t_grid[g], Pk.data());
        double avg_mat[20][20];
        for (int a = 0; a < S; ++a) {
            for (int b = 0; b < S; ++b) {
                double avg_p = 0.25 * (
                    static_cast<double>(Pk[0 * S * S + a * S + b]) +
                    static_cast<double>(Pk[1 * S * S + a * S + b]) +
                    static_cast<double>(Pk[2 * S * S + a * S + b]) +
                    static_cast<double>(Pk[3 * S * S + a * S + b])
                );
                avg_mat[a][b] = avg_p;
                logP_grid[g * S * S + a * S + b] = static_cast<float>(std::log(std::max(1e-30, avg_p)));
            }
        }
        if (aln.is_dna) {
            const int pA[10] = {0, 1, 2, 3, 0, 0, 0, 1, 1, 2};
            const int pB[10] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
            for (int u = 0; u < 10; ++u) {
                int a = pA[u], b = pB[u];
                double joint_p = (a == b)
                    ? (model.pi[a] * avg_mat[a][a])
                    : (0.5 * (model.pi[a] * avg_mat[a][b] + model.pi[b] * avg_mat[b][a]));
                dna_logP_pair[g][u] = static_cast<float>(std::log(std::max(1e-30, joint_p)));
            }
        }
    }

    if (aln.is_dna) {
        // Compute a weak 0.5-site prior at t = 0.5 under the model for high-gap stability
        std::vector<float> Pk_prior(4 * 16);
        model.compute_P(0.5, Pk_prior.data());
        const int pA[10] = {0, 1, 2, 3, 0, 0, 0, 1, 1, 2};
        const int pB[10] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
        for (int u = 0; u < 10; ++u) {
            int a = pA[u], b = pB[u];
            double avg_ab = 0.25 * (Pk_prior[0*16 + a*4 + b] + Pk_prior[1*16 + a*4 + b] + Pk_prior[2*16 + a*4 + b] + Pk_prior[3*16 + a*4 + b]);
            double avg_ba = 0.25 * (Pk_prior[0*16 + b*4 + a] + Pk_prior[1*16 + b*4 + a] + Pk_prior[2*16 + b*4 + a] + Pk_prior[3*16 + b*4 + a]);
            double prob = (a == b) ? (model.pi[a] * avg_ab) : (model.pi[a] * avg_ab + model.pi[b] * avg_ba);
            dna_prior_pair[u] = 0.5 * prob;
        }

        // Build bitvectors for fast popcnt over weight-1 patterns, plus list of weight > 1 patterns
        std::vector<int> w1_pats;
        std::vector<int> wgt_pats;
        for (int p = 0; p < P; ++p) {
            if (aln.pattern_weights[p] == 1) w1_pats.push_back(p);
            else wgt_pats.push_back(p);
        }
        const int num_w1 = static_cast<int>(w1_pats.size());
        const int num_words = (num_w1 + 63) / 64;
        std::vector<uint64_t> bits_A(static_cast<size_t>(N) * num_words, 0ULL);
        std::vector<uint64_t> bits_C(static_cast<size_t>(N) * num_words, 0ULL);
        std::vector<uint64_t> bits_G(static_cast<size_t>(N) * num_words, 0ULL);
        std::vector<uint64_t> bits_T(static_cast<size_t>(N) * num_words, 0ULL);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            const uint8_t* row = &aln.tip_states[static_cast<size_t>(i) * P];
            uint64_t* bA = &bits_A[static_cast<size_t>(i) * num_words];
            uint64_t* bC = &bits_C[static_cast<size_t>(i) * num_words];
            uint64_t* bG = &bits_G[static_cast<size_t>(i) * num_words];
            uint64_t* bT = &bits_T[static_cast<size_t>(i) * num_words];
            for (int idx = 0; idx < num_w1; ++idx) {
                uint8_t s = row[w1_pats[idx]];
                int w = idx >> 6;
                uint64_t mask = 1ULL << (idx & 63);
                if (s == 0) bA[w] |= mask;
                else if (s == 1) bC[w] |= mask;
                else if (s == 2) bG[w] |= mask;
                else if (s == 3) bT[w] |= mask;
            }
        }

        const double piA = model.pi[0], piC = model.pi[1], piG = model.pi[2], piT = model.pi[3];
        const double piR = piA + piG;
        const double piY = piC + piT;
        const double k1 = 2.0 * piA * piG / std::max(1e-12, piR);
        const double k2 = 2.0 * piC * piT / std::max(1e-12, piY);
        const double k3 = 2.0 * piR * piY;

        // Lookup table mapping (si * 4 + sj) to pair index 0..9
        static constexpr int PAIR_LUT[16] = {
            0, 4, 5, 6,
            4, 1, 7, 8,
            5, 7, 2, 9,
            6, 8, 9, 3
        };

        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < N; ++i) {
            const uint64_t* bAi = &bits_A[static_cast<size_t>(i) * num_words];
            const uint64_t* bCi = &bits_C[static_cast<size_t>(i) * num_words];
            const uint64_t* bGi = &bits_G[static_cast<size_t>(i) * num_words];
            const uint64_t* bTi = &bits_T[static_cast<size_t>(i) * num_words];
            const uint8_t* row_i = &aln.tip_states[static_cast<size_t>(i) * P];

            for (int j = i + 1; j < N; ++j) {
                const uint64_t* bAj = &bits_A[static_cast<size_t>(j) * num_words];
                const uint64_t* bCj = &bits_C[static_cast<size_t>(j) * num_words];
                const uint64_t* bGj = &bits_G[static_cast<size_t>(j) * num_words];
                const uint64_t* bTj = &bits_T[static_cast<size_t>(j) * num_words];

                int cnt[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

                for (int w = 0; w < num_words; ++w) {
                    uint64_t ai = bAi[w], ci = bCi[w], gi = bGi[w], ti = bTi[w];
                    uint64_t aj = bAj[w], cj = bCj[w], gj = bGj[w], tj = bTj[w];
                    cnt[0] += __builtin_popcountll(ai & aj);
                    cnt[1] += __builtin_popcountll(ci & cj);
                    cnt[2] += __builtin_popcountll(gi & gj);
                    cnt[3] += __builtin_popcountll(ti & tj);
                    cnt[4] += __builtin_popcountll((ai & cj) | (ci & aj));
                    cnt[5] += __builtin_popcountll((ai & gj) | (gi & aj));
                    cnt[6] += __builtin_popcountll((ai & tj) | (ti & aj));
                    cnt[7] += __builtin_popcountll((ci & gj) | (gi & cj));
                    cnt[8] += __builtin_popcountll((ci & tj) | (ti & cj));
                    cnt[9] += __builtin_popcountll((gi & tj) | (ti & gj));
                }

                if (!wgt_pats.empty()) {
                    const uint8_t* row_j = &aln.tip_states[static_cast<size_t>(j) * P];
                    for (int p : wgt_pats) {
                        uint8_t si = row_i[p];
                        uint8_t sj = row_j[p];
                        if (si < 4 && sj < 4) {
                            cnt[PAIR_LUT[(si << 2) | sj]] += aln.pattern_weights[p];
                        }
                    }
                }

                int matches = cnt[0] + cnt[1] + cnt[2] + cnt[3];
                int ti_ag   = cnt[5];
                int ti_ct   = cnt[8];
                int tv      = cnt[4] + cnt[6] + cnt[7] + cnt[9];
                int overlap = matches + ti_ag + ti_ct + tv;

                float fc[10];
                for (int u = 0; u < 10; ++u) {
                    fc[u] = static_cast<float>(cnt[u] + dna_prior_pair[u]);
                }

                double eff_L = static_cast<double>(overlap) + 0.5;
                double c_ag  = static_cast<double>(ti_ag) + dna_prior_pair[5];
                double c_ct  = static_cast<double>(ti_ct) + dna_prior_pair[8];
                double c_tv  = static_cast<double>(tv) + (dna_prior_pair[4] + dna_prior_pair[6] + dna_prior_pair[7] + dna_prior_pair[9]);

                // Analytical TN93+Gamma initial estimate
                double P1 = c_ag / eff_L;
                double P2 = c_ct / eff_L;
                double Qv = c_tv / eff_L;
                double w1 = std::max(0.02, 1.0 - P1 / std::max(1e-6, k1) - Qv / std::max(1e-6, 2.0 * piR));
                double w2 = std::max(0.02, 1.0 - P2 / std::max(1e-6, k2) - Qv / std::max(1e-6, 2.0 * piY));
                double w3 = std::max(0.02, 1.0 - Qv / std::max(1e-6, k3));
                double d_tn = alpha * (
                    k1 * (std::pow(w1, -1.0 / alpha) - 1.0) +
                    k2 * (std::pow(w2, -1.0 / alpha) - 1.0) +
                    (k3 - k1 * piY / std::max(1e-6, piR) - k2 * piR / std::max(1e-6, piY)) * (std::pow(w3, -1.0 / alpha) - 1.0)
                );
                d_tn = std::clamp(d_tn, t_min, t_max);

                // Refine with exact 10-pair GTR+G4 1D ML search around d_tn
                int g0 = static_cast<int>(std::round(std::log(d_tn / t_min) / log_ratio));
                g0 = std::clamp(g0, 0, G - 1);
                int g_lo = std::max(0, g0 - 6);
                int g_hi = std::min(G - 1, g0 + 6);

                auto eval_g = [&](int g) -> float {
                    const auto& lp = dna_logP_pair[g];
                    return fc[0] * lp[0] + fc[1] * lp[1] + fc[2] * lp[2] + fc[3] * lp[3]
                         + fc[4] * lp[4] + fc[5] * lp[5] + fc[6] * lp[6] + fc[7] * lp[7]
                         + fc[8] * lp[8] + fc[9] * lp[9];
                };

                int best_g = g0;
                float best_ll = eval_g(g0);
                for (int g = g_lo; g <= g_hi; ++g) {
                    if (g == g0) continue;
                    float ll = eval_g(g);
                    if (ll > best_ll) {
                        best_ll = ll;
                        best_g = g;
                    }
                }
                // Expand search if peak is at boundary of window
                while (best_g > 0) {
                    float ll = eval_g(best_g - 1);
                    if (ll > best_ll) { best_ll = ll; best_g--; }
                    else break;
                }
                while (best_g < G - 1) {
                    float ll = eval_g(best_g + 1);
                    if (ll > best_ll) { best_ll = ll; best_g++; }
                    else break;
                }

                double d_ml = t_grid[best_g];
                if (best_g > 0 && best_g < G - 1) {
                    double y0 = eval_g(best_g - 1);
                    double y1 = best_ll;
                    double y2 = eval_g(best_g + 1);
                    double denom = 2.0 * (y0 - 2.0 * y1 + y2);
                    if (denom < -1e-12) {
                        double delta = std::clamp((y0 - y2) / denom, -0.5, 0.5);
                        d_ml = t_min * std::exp((best_g + delta) * log_ratio);
                    }
                }
                if (matches == overlap && overlap > 0) {
                    d_ml = 0.0001;
                }
                float d_val = static_cast<float>(std::clamp(d_ml, 0.0001, 6.0));
                float v_val = static_cast<float>((d_val + 0.02f) / std::max(1.0, static_cast<double>(overlap)));
                D_mat[static_cast<size_t>(i) * N + j] = D_mat[static_cast<size_t>(j) * N + i] = d_val;
                V_mat[static_cast<size_t>(i) * N + j] = V_mat[static_cast<size_t>(j) * N + i] = v_val;
            }
        }
    } else {
        // Protein (S = 20): build compact list of non-gap sites per taxon
        struct NonGapSite {
            int p;
            uint8_t state;
            int32_t weight;
        };
        std::vector<std::vector<NonGapSite>> non_gaps(N);
        for (int i = 0; i < N; ++i) {
            const uint8_t* row = &aln.tip_states[static_cast<size_t>(i) * P];
            for (int p = 0; p < P; ++p) {
                if (row[p] < 20) {
                    non_gaps[i].push_back({p, row[p], aln.pattern_weights[p]});
                }
            }
        }

        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < N; ++i) {
            const auto& ng_i = non_gaps[i];
            const bool use_hist = (ng_i.size() > 128);
            std::vector<std::pair<int, float>> pair_events;
            if (!use_hist) pair_events.reserve(ng_i.size());
            alignas(32) float pair_hist[400];

            for (int j = i + 1; j < N; ++j) {
                const uint8_t* row_j = &aln.tip_states[static_cast<size_t>(j) * P];
                int overlap = 0;
                int matches = 0;
                if (!use_hist) {
                    pair_events.clear();
                    for (const auto& item : ng_i) {
                        uint8_t sj = row_j[item.p];
                        if (sj < 20) {
                            overlap += item.weight;
                            if (item.state == sj) matches += item.weight;
                            pair_events.push_back({static_cast<int>(item.state) * 20 + sj, static_cast<float>(item.weight)});
                        }
                    }
                } else {
                    std::memset(pair_hist, 0, sizeof(pair_hist));
                    for (const auto& item : ng_i) {
                        uint8_t sj = row_j[item.p];
                        if (sj < 20) {
                            overlap += item.weight;
                            if (item.state == sj) matches += item.weight;
                            pair_hist[static_cast<int>(item.state) * 20 + sj] += static_cast<float>(item.weight);
                        }
                    }
                }

                if (overlap == 0) {
                    float d_val = 2.0f;
                    float v_val = 10.0f;
                    D_mat[static_cast<size_t>(i) * N + j] = D_mat[static_cast<size_t>(j) * N + i] = d_val;
                    V_mat[static_cast<size_t>(i) * N + j] = V_mat[static_cast<size_t>(j) * N + i] = v_val;
                    continue;
                }
                if (matches == overlap) {
                    float d_val = 0.0001f;
                    float v_val = (d_val + 0.02f) / static_cast<float>(overlap);
                    D_mat[static_cast<size_t>(i) * N + j] = D_mat[static_cast<size_t>(j) * N + i] = d_val;
                    V_mat[static_cast<size_t>(i) * N + j] = V_mat[static_cast<size_t>(j) * N + i] = v_val;
                    continue;
                }

                // Gamma-corrected p-distance initial estimate
                double p_diff = static_cast<double>(overlap - matches) / overlap;
                double w = std::max(0.02, 1.0 - (20.0 / 19.0) * p_diff);
                double d_init = std::clamp(0.95 * alpha * (std::pow(w, -1.0 / alpha) - 1.0), t_min, t_max);

                int g0 = static_cast<int>(std::round(std::log(d_init / t_min) / log_ratio));
                g0 = std::clamp(g0, 0, G - 1);

                auto eval_g = [&](int g) -> float {
                    const float* tbl = &logP_grid[g * 400];
                    float sum = 0.0f;
                    if (!use_hist) {
                        for (const auto& ev : pair_events) {
                            sum += ev.second * tbl[ev.first];
                        }
                    } else {
                        #pragma omp simd reduction(+:sum)
                        for (int k = 0; k < 400; ++k) {
                            sum += pair_hist[k] * tbl[k];
                        }
                    }
                    return sum;
                };

                int g_lo = std::max(0, g0 - 5);
                int g_hi = std::min(G - 1, g0 + 5);
                int best_g = g0;
                float best_ll = eval_g(g0);
                for (int g = g_lo; g <= g_hi; ++g) {
                    if (g == g0) continue;
                    float ll = eval_g(g);
                    if (ll > best_ll) {
                        best_ll = ll;
                        best_g = g;
                    }
                }
                while (best_g > 0) {
                    float ll = eval_g(best_g - 1);
                    if (ll > best_ll) { best_ll = ll; best_g--; }
                    else break;
                }
                while (best_g < G - 1) {
                    float ll = eval_g(best_g + 1);
                    if (ll > best_ll) { best_ll = ll; best_g++; }
                    else break;
                }

                double d_ml = t_grid[best_g];
                if (best_g > 0 && best_g < G - 1) {
                    double y0 = eval_g(best_g - 1);
                    double y1 = best_ll;
                    double y2 = eval_g(best_g + 1);
                    double denom = 2.0 * (y0 - 2.0 * y1 + y2);
                    if (denom < -1e-12) {
                        double delta = std::clamp((y0 - y2) / denom, -0.5, 0.5);
                        d_ml = t_min * std::exp((best_g + delta) * log_ratio);
                    }
                }
                // Mild shrinkage toward 1.0 when overlap is tiny (< 10 sites)
                if (overlap < 10) {
                    double w_obs = overlap / 10.0;
                    d_ml = w_obs * d_ml + (1.0 - w_obs) * 1.2;
                }
                float d_val = static_cast<float>(std::clamp(d_ml, 0.0001, 6.0));
                float v_val = static_cast<float>((d_val + 0.02f) / static_cast<double>(overlap));
                D_mat[static_cast<size_t>(i) * N + j] = D_mat[static_cast<size_t>(j) * N + i] = d_val;
                V_mat[static_cast<size_t>(i) * N + j] = V_mat[static_cast<size_t>(j) * N + i] = v_val;
            }
        }
    }
}

// Fast MVR-BIONJ with Top-K Candidate Caching for O(N^2) scaling up to 10,000 taxa
inline TreeTopology build_bionj_tree(int N, std::vector<float>& D, std::vector<float>& V) {
    TreeTopology tree;
    tree.num_taxa = N;
    if (N < 3) {
        tree.num_nodes = N;
        return tree;
    }
    tree.num_nodes = 2 * N - 2;
    tree.root = 2 * N - 3;
    tree.parent.assign(tree.num_nodes, -1);
    tree.parent_len.assign(tree.num_nodes, 0.0);
    tree.children.assign(tree.num_nodes, {-1, -1, -1});
    tree.deg.assign(tree.num_nodes, 0);

    // Map active cluster slot s in [0..N-1] to tree node index
    std::vector<int> cluster_node(N);
    std::vector<int> active_list(N);
    std::vector<uint8_t> is_active(N, 1);
    std::vector<double> row_sum(N, 0.0);

    for (int i = 0; i < N; ++i) {
        cluster_node[i] = i;
        active_list[i] = i;
        double s = 0.0;
        const float* Di = &D[static_cast<size_t>(i) * N];
        for (int j = 0; j < N; ++j) {
            if (i != j) s += Di[j];
        }
        row_sum[i] = s;
    }

    constexpr int K_CAND = 32;
    std::vector<std::array<int, K_CAND>> cand_j(N);
    std::vector<int> cand_cnt(N, 0);

    int next_internal = N;
    const bool use_cand_cache = (N > 600);

    for (int step = 0; step < N - 3; ++step) {
        int r = static_cast<int>(active_list.size());
        double inv_r2 = 1.0 / (r - 2.0);

        std::vector<float> u_vec(N, 0.0f);
        for (int i : active_list) {
            u_vec[i] = static_cast<float>(row_sum[i] * inv_r2);
        }

        if (use_cand_cache && (step % 24 == 0)) {
            // Parallel refresh of top-K candidates per active row
            #pragma omp parallel for schedule(static)
            for (int idx_i = 0; idx_i < r; ++idx_i) {
                int i = active_list[idx_i];
                const float* Di = &D[static_cast<size_t>(i) * N];
                float ui = u_vec[i];
                std::pair<float, int> top[K_CAND];
                int cnt = 0;
                float worst_val = std::numeric_limits<float>::infinity();
                int worst_pos = 0;

                for (int idx_j = 0; idx_j < idx_i; ++idx_j) {
                    int j = active_list[idx_j];
                    float q = Di[j] - ui - u_vec[j];
                    if (cnt < K_CAND) {
                        top[cnt] = {q, j};
                        if (cnt == 0 || q > worst_val) {
                            worst_val = q;
                            worst_pos = cnt;
                        }
                        cnt++;
                    } else if (q < worst_val) {
                        top[worst_pos] = {q, j};
                        worst_val = top[0].first;
                        worst_pos = 0;
                        for (int k = 1; k < K_CAND; ++k) {
                            if (top[k].first > worst_val) {
                                worst_val = top[k].first;
                                worst_pos = k;
                            }
                        }
                    }
                }
                cand_cnt[i] = cnt;
                for (int k = 0; k < cnt; ++k) cand_j[i][k] = top[k].second;
            }
        }

        int best_a = -1, best_b = -1;
        float best_q = std::numeric_limits<float>::infinity();

        if (!use_cand_cache) {
            #pragma omp parallel
            {
                float loc_q = std::numeric_limits<float>::infinity();
                int loc_a = -1, loc_b = -1;
                #pragma omp for schedule(dynamic, 16) nowait
                for (int idx_i = 1; idx_i < r; ++idx_i) {
                    int i = active_list[idx_i];
                    const float* Di = &D[static_cast<size_t>(i) * N];
                    float ui = u_vec[i];
                    for (int idx_j = 0; idx_j < idx_i; ++idx_j) {
                        int j = active_list[idx_j];
                        float q = Di[j] - ui - u_vec[j];
                        if (q < loc_q) {
                            loc_q = q;
                            loc_a = j;
                            loc_b = i;
                        }
                    }
                }
                #pragma omp critical
                {
                    if (loc_q < best_q || (loc_q == best_q && loc_a < best_a)) {
                        best_q = loc_q;
                        best_a = loc_a;
                        best_b = loc_b;
                    }
                }
            }
        } else {
            // Fast scan over cached candidates
            for (int idx_i = 1; idx_i < r; ++idx_i) {
                int i = active_list[idx_i];
                const float* Di = &D[static_cast<size_t>(i) * N];
                float ui = u_vec[i];
                int cnt = cand_cnt[i];
                int valid_found = 0;
                for (int k = 0; k < cnt; ++k) {
                    int j = cand_j[i][k];
                    if (!is_active[j] || j == i) continue;
                    valid_found++;
                    float q = Di[j] - ui - u_vec[j];
                    if (q < best_q) {
                        best_q = q;
                        best_a = std::min(i, j);
                        best_b = std::max(i, j);
                    }
                }
                if (valid_found == 0) {
                    for (int idx_j = 0; idx_j < idx_i; ++idx_j) {
                        int j = active_list[idx_j];
                        float q = Di[j] - ui - u_vec[j];
                        if (q < best_q) {
                            best_q = q;
                            best_a = j;
                            best_b = i;
                        }
                    }
                }
            }
        }

        int a = best_a;
        int b = best_b;
        double dab = D[static_cast<size_t>(a) * N + b];
        double tau = 0.5 * dab + 0.5 * (row_sum[a] - row_sum[b]) * inv_r2;
        double tbu = dab - tau;
        tau = std::clamp(tau, 1e-5, 5.0);
        tbu = std::clamp(tbu, 1e-5, 5.0);

        int node_a = cluster_node[a];
        int node_b = cluster_node[b];
        int node_u = next_internal++;

        tree.parent[node_a] = node_u;
        tree.parent_len[node_a] = tau;
        tree.parent[node_b] = node_u;
        tree.parent_len[node_b] = tbu;
        tree.children[node_u] = {node_a, node_b, -1};
        tree.deg[node_u] = 2;

        // Deactivate b, reuse slot a for merged cluster u
        is_active[b] = 0;
        cluster_node[a] = node_u;

        // Remove b from active_list
        auto it_b = std::lower_bound(active_list.begin(), active_list.end(), b);
        if (it_b != active_list.end() && *it_b == b) {
            active_list.erase(it_b);
        }

        const int new_r = static_cast<int>(active_list.size());
        float* Da = &D[static_cast<size_t>(a) * N];
        float* Db = &D[static_cast<size_t>(b) * N];
        float* Va = &V[static_cast<size_t>(a) * N];
        float* Vb = &V[static_cast<size_t>(b) * N];
        const float vab = Va[b];

        double new_row_sum_a = 0.0;
        #pragma omp parallel for reduction(+:new_row_sum_a) schedule(static) if (new_r > 500)
        for (int idx_k = 0; idx_k < new_r; ++idx_k) {
            int k = active_list[idx_k];
            if (k == a) continue;
            float dak = Da[k];
            float dbk = Db[k];
            float vak = Va[k];
            float vbk = Vb[k];

            // MVR / BIONJ variance-weighted reduction preserving shared-path covariance
            float lam = (vak + vbk > 1e-12f) ? (vbk / (vak + vbk)) : 0.5f;
            lam = std::clamp(lam, 0.05f, 0.95f);

            float duk = std::max(0.0f, lam * (dak - static_cast<float>(tau)) + (1.0f - lam) * (dbk - static_cast<float>(tbu)));
            float vuk = std::max(1e-6f, lam * vak + (1.0f - lam) * vbk - lam * (1.0f - lam) * std::min(vab, vak + vbk));

            Da[k] = D[static_cast<size_t>(k) * N + a] = duk;
            Va[k] = V[static_cast<size_t>(k) * N + a] = vuk;

            row_sum[k] += static_cast<double>(duk) - static_cast<double>(dak) - static_cast<double>(dbk);
            new_row_sum_a += static_cast<double>(duk);

            if (use_cand_cache && k > a) {
                if (cand_cnt[k] < K_CAND) {
                    cand_j[k][cand_cnt[k]++] = a;
                } else {
                    cand_j[k][step % K_CAND] = a;
                }
            }
        }
        Da[a] = 0.0f;
        Va[a] = 0.0f;
        row_sum[a] = new_row_sum_a;
    }

    // Final 3 clusters join at root = 2*N - 3
    int c0 = active_list[0];
    int c1 = active_list[1];
    int c2 = active_list[2];
    double d01 = D[static_cast<size_t>(c0) * N + c1];
    double d02 = D[static_cast<size_t>(c0) * N + c2];
    double d12 = D[static_cast<size_t>(c1) * N + c2];

    double t0 = std::clamp(0.5 * (d01 + d02 - d12), 1e-5, 5.0);
    double t1 = std::clamp(0.5 * (d01 + d12 - d02), 1e-5, 5.0);
    double t2 = std::clamp(0.5 * (d02 + d12 - d01), 1e-5, 5.0);

    int n0 = cluster_node[c0];
    int n1 = cluster_node[c1];
    int n2 = cluster_node[c2];
    int root = next_internal; // 2*N - 3
    tree.root = root;
    tree.parent[n0] = root; tree.parent_len[n0] = t0;
    tree.parent[n1] = root; tree.parent_len[n1] = t1;
    tree.parent[n2] = root; tree.parent_len[n2] = t2;
    tree.children[root] = {n0, n1, n2};
    tree.deg[root] = 3;

    return tree;
}

} // namespace phylo
