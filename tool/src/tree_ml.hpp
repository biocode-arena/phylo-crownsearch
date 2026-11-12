#pragma once
#include "alignment.hpp"
#include "models.hpp"
#include "distance_nj.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <omp.h>

namespace phylo {

struct TempCLV {
    std::vector<float> clv;
    std::vector<float> scale;
    std::vector<uint8_t> gap;

    void allocate(int P, int KS) {
        clv.assign(static_cast<size_t>(P) * KS, 1.0f);
        scale.assign(P, 0.0f);
        gap.assign(P, 0);
    }
};

struct NodeView {
    int node_id = -1; // < N if leaf, >= N if internal (or -1 if temporary buffer)
    const float* clv = nullptr;
    const float* scale = nullptr;
    const uint8_t* gap = nullptr;
};

class TreeML {
public:
    const Alignment& aln;
    SubstitutionModel model;
    TreeTopology tree;

    int N = 0;
    int P = 0;
    int S = 4;
    int KS = 16;

    // CLV storage for internal nodes N .. 2*N - 3 (total N - 2 internal nodes)
    std::vector<float> clv_storage;
    std::vector<float> scale_storage;
    std::vector<uint8_t> gap_storage;

    // Scratch buffers for NNI and SPR
    std::vector<TempCLV> temp_clvs;
    std::vector<float> eigen_proj_buf;
    std::vector<float> spr_wp_buf;

    TreeML(const Alignment& a, const SubstitutionModel& m, const TreeTopology& t)
        : aln(a), model(m), tree(t)
    {
        N = aln.num_taxa;
        P = aln.num_patterns;
        S = aln.S;
        KS = 4 * S;

        int num_internal = std::max(1, N - 2);
        clv_storage.assign(static_cast<size_t>(num_internal) * P * KS, 1.0f);
        scale_storage.assign(static_cast<size_t>(num_internal) * P, 0.0f);
        gap_storage.assign(static_cast<size_t>(num_internal) * P, 0);

        temp_clvs.resize(24);
        for (auto& tc : temp_clvs) tc.allocate(P, KS);
        eigen_proj_buf.resize(static_cast<size_t>(P) * KS);
        spr_wp_buf.resize(static_cast<size_t>(3) * P * KS);
    }

    inline float* node_clv(int u) {
        return &clv_storage[static_cast<size_t>(u - N) * P * KS];
    }
    inline const float* node_clv(int u) const {
        return &clv_storage[static_cast<size_t>(u - N) * P * KS];
    }
    inline float* node_scale(int u) {
        return &scale_storage[static_cast<size_t>(u - N) * P];
    }
    inline const float* node_scale(int u) const {
        return &scale_storage[static_cast<size_t>(u - N) * P];
    }
    inline uint8_t* node_gap(int u) {
        return &gap_storage[static_cast<size_t>(u - N) * P];
    }
    inline const uint8_t* node_gap(int u) const {
        return &gap_storage[static_cast<size_t>(u - N) * P];
    }

    inline NodeView get_view(int u) const {
        if (u < N) {
            return NodeView{u, nullptr, nullptr, nullptr};
        }
        return NodeView{u, node_clv(u), node_scale(u), node_gap(u)};
    }

    inline NodeView get_temp_view(int temp_idx) const {
        return NodeView{-1, temp_clvs[temp_idx].clv.data(),
                        temp_clvs[temp_idx].scale.data(),
                        temp_clvs[temp_idx].gap.data()};
    }

    // Build tip lookup table: tip_table[code * KS + k * S + i] = sum_{j in mask(code)} P[k][i*S + j]
    void build_tip_table(const float* P_mat, std::vector<float>& tip_table) const {
        int num_codes = aln.num_tip_codes;
        tip_table.resize(static_cast<size_t>(num_codes) * KS);
        for (int code = 0; code < num_codes; ++code) {
            float* dst = &tip_table[static_cast<size_t>(code) * KS];
            if (code < S) {
                for (int k = 0; k < 4; ++k) {
                    const float* Pk = P_mat + k * S * S;
                    for (int i = 0; i < S; ++i) {
                        dst[k * S + i] = Pk[i * S + code];
                    }
                }
            } else {
                uint32_t mask = aln.tip_mask[code];
                for (int k = 0; k < 4; ++k) {
                    const float* Pk = P_mat + k * S * S;
                    for (int i = 0; i < S; ++i) {
                        float sum = 0.0f;
                        for (int j = 0; j < S; ++j) {
                            if (mask & (1u << j)) sum += Pk[i * S + j];
                        }
                        dst[k * S + i] = sum;
                    }
                }
            }
        }
    }

    // Compute conditional likelihood vector combining child v0 (at length t0) and child v1 (at length t1)
    void compute_combined_clv(
        const NodeView& v0, double t0,
        const NodeView& v1, double t1,
        float* __restrict__ out_clv,
        float* __restrict__ out_scale,
        uint8_t* __restrict__ out_gap) const
    {
        alignas(32) float P0[4 * 400];
        alignas(32) float P1[4 * 400];
        alignas(32) float P0T[4 * 400];
        alignas(32) float P1T[4 * 400];
        model.compute_P(t0, P0);
        model.compute_P(t1, P1);

        const bool is_leaf0 = (v0.node_id >= 0 && v0.node_id < N);
        const bool is_leaf1 = (v1.node_id >= 0 && v1.node_id < N);

        std::vector<float> tip_table0, tip_table1;
        const uint8_t* tip_row0 = nullptr;
        const uint8_t* tip_row1 = nullptr;

        if (is_leaf0) {
            build_tip_table(P0, tip_table0);
            tip_row0 = &aln.tip_states[static_cast<size_t>(v0.node_id) * P];
        } else if (S == 20) {
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 20; ++i) {
                    for (int j = 0; j < 20; ++j) {
                        P0T[k * 400 + j * 20 + i] = P0[k * 400 + i * 20 + j];
                    }
                }
            }
        }
        if (is_leaf1) {
            build_tip_table(P1, tip_table1);
            tip_row1 = &aln.tip_states[static_cast<size_t>(v1.node_id) * P];
        } else if (S == 20) {
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 20; ++i) {
                    for (int j = 0; j < 20; ++j) {
                        P1T[k * 400 + j * 20 + i] = P1[k * 400 + i * 20 + j];
                    }
                }
            }
        }

        const int loc_S = S;
        const int loc_KS = KS;
        const bool run_par = (!omp_in_parallel() && P >= 256);

        #pragma omp parallel for schedule(static) if (run_par)
        for (int p = 0; p < P; ++p) {
            bool g0 = is_leaf0 ? (tip_row0[p] == GAP_STATE) : (v0.gap[p] != 0);
            bool g1 = is_leaf1 ? (tip_row1[p] == GAP_STATE) : (v1.gap[p] != 0);

            if (g0 && g1) {
                out_gap[p] = 1;
                out_scale[p] = 0.0f;
                continue;
            }
            out_gap[p] = 0;

            alignas(32) float msg0_buf[80];
            alignas(32) float msg1_buf[80];
            const float* m0 = nullptr;
            const float* m1 = nullptr;

            if (!g0) {
                if (is_leaf0) {
                    m0 = &tip_table0[static_cast<size_t>(tip_row0[p]) * loc_KS];
                } else {
                    const float* c0 = v0.clv + static_cast<size_t>(p) * loc_KS;
                    if (loc_S == 4) {
                        for (int k = 0; k < 4; ++k) {
                            const float* Pk = P0 + k * 16;
                            const float* ck = c0 + k * 4;
                            float c_0 = ck[0], c_1 = ck[1], c_2 = ck[2], c_3 = ck[3];
                            msg0_buf[k * 4 + 0] = Pk[0] * c_0 + Pk[1] * c_1 + Pk[2] * c_2 + Pk[3] * c_3;
                            msg0_buf[k * 4 + 1] = Pk[4] * c_0 + Pk[5] * c_1 + Pk[6] * c_2 + Pk[7] * c_3;
                            msg0_buf[k * 4 + 2] = Pk[8] * c_0 + Pk[9] * c_1 + Pk[10] * c_2 + Pk[11] * c_3;
                            msg0_buf[k * 4 + 3] = Pk[12] * c_0 + Pk[13] * c_1 + Pk[14] * c_2 + Pk[15] * c_3;
                        }
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            const float* PTk = P0T + k * 400;
                            const float* ck = c0 + k * 20;
                            float* dst = msg0_buf + k * 20;
                            float c_0 = ck[0];
                            #pragma omp simd
                            for (int i = 0; i < 20; ++i) dst[i] = c_0 * PTk[i];
                            for (int j = 1; j < 20; ++j) {
                                float cj = ck[j];
                                const float* PTrow = PTk + j * 20;
                                #pragma omp simd
                                for (int i = 0; i < 20; ++i) dst[i] += cj * PTrow[i];
                            }
                        }
                    }
                    m0 = msg0_buf;
                }
            }

            if (!g1) {
                if (is_leaf1) {
                    m1 = &tip_table1[static_cast<size_t>(tip_row1[p]) * loc_KS];
                } else {
                    const float* c1 = v1.clv + static_cast<size_t>(p) * loc_KS;
                    if (loc_S == 4) {
                        for (int k = 0; k < 4; ++k) {
                            const float* Pk = P1 + k * 16;
                            const float* ck = c1 + k * 4;
                            float c_0 = ck[0], c_1 = ck[1], c_2 = ck[2], c_3 = ck[3];
                            msg1_buf[k * 4 + 0] = Pk[0] * c_0 + Pk[1] * c_1 + Pk[2] * c_2 + Pk[3] * c_3;
                            msg1_buf[k * 4 + 1] = Pk[4] * c_0 + Pk[5] * c_1 + Pk[6] * c_2 + Pk[7] * c_3;
                            msg1_buf[k * 4 + 2] = Pk[8] * c_0 + Pk[9] * c_1 + Pk[10] * c_2 + Pk[11] * c_3;
                            msg1_buf[k * 4 + 3] = Pk[12] * c_0 + Pk[13] * c_1 + Pk[14] * c_2 + Pk[15] * c_3;
                        }
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            const float* PTk = P1T + k * 400;
                            const float* ck = c1 + k * 20;
                            float* dst = msg1_buf + k * 20;
                            float c_0 = ck[0];
                            #pragma omp simd
                            for (int i = 0; i < 20; ++i) dst[i] = c_0 * PTk[i];
                            for (int j = 1; j < 20; ++j) {
                                float cj = ck[j];
                                const float* PTrow = PTk + j * 20;
                                #pragma omp simd
                                for (int i = 0; i < 20; ++i) dst[i] += cj * PTrow[i];
                            }
                        }
                    }
                    m1 = msg1_buf;
                }
            }

            float* dst_p = out_clv + static_cast<size_t>(p) * loc_KS;
            float sc0 = (is_leaf0 || g0) ? 0.0f : v0.scale[p];
            float sc1 = (is_leaf1 || g1) ? 0.0f : v1.scale[p];

            if (g0) {
                std::memcpy(dst_p, m1, loc_KS * sizeof(float));
                out_scale[p] = sc1;
            } else if (g1) {
                std::memcpy(dst_p, m0, loc_KS * sizeof(float));
                out_scale[p] = sc0;
            } else {
                float max_v = 0.0f;
                for (int idx = 0; idx < loc_KS; ++idx) {
                    float val = m0[idx] * m1[idx];
                    dst_p[idx] = val;
                    if (val > max_v) max_v = val;
                }
                float sc = sc0 + sc1;
                if (max_v < 1e-4f && max_v > 0.0f) {
                    float inv_m = 1.0f / max_v;
                    for (int idx = 0; idx < loc_KS; ++idx) dst_p[idx] *= inv_m;
                    sc += std::log(max_v);
                }
                out_scale[p] = sc;
            }
        }
    }

    void update_node_clv(int u) {
        int c0 = tree.children[u][0];
        int c1 = tree.children[u][1];
        compute_combined_clv(
            get_view(c0), tree.parent_len[c0],
            get_view(c1), tree.parent_len[c1],
            node_clv(u), node_scale(u), node_gap(u)
        );
    }

    // Full post-order update of all CLVs toward tree.root
    void update_all_clvs() {
        std::vector<int> order;
        order.reserve(tree.num_nodes);
        std::vector<int> stack = {tree.root};
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            order.push_back(u);
            for (int i = 0; i < tree.deg[u]; ++i) {
                int c = tree.children[u][i];
                if (c >= N) stack.push_back(c);
            }
        }
        // Reverse order is post-order (children before parents), skipping index 0 which is tree.root
        for (int idx = static_cast<int>(order.size()) - 1; idx >= 1; --idx) {
            update_node_clv(order[idx]);
        }
    }

    // Move virtual root one step from R = tree.root to child v (where v >= N and parent[v] == R)
    void reroot_to_child(int v) {
        int R = tree.root;
        if (v == R) return;
        int o0 = -1, o1 = -1;
        for (int i = 0; i < 3; ++i) {
            int c = tree.children[R][i];
            if (c != v) {
                if (o0 == -1) o0 = c;
                else o1 = c;
            }
        }
        double len_Rv = tree.parent_len[v];
        tree.parent[R] = v;
        tree.parent_len[R] = len_Rv;
        tree.children[R] = {o0, o1, -1};
        tree.deg[R] = 2;
        update_node_clv(R);

        int v0 = tree.children[v][0];
        int v1 = tree.children[v][1];
        tree.parent[v] = -1;
        tree.parent_len[v] = 0.0;
        tree.children[v] = {v0, v1, R};
        tree.deg[v] = 3;
        tree.root = v;
    }

    // Move virtual root from current tree.root to any internal node target
    void move_virtual_root_to(int target) {
        if (target == tree.root) return;
        std::vector<int> path;
        int cur = target;
        while (cur != tree.root && cur != -1) {
            path.push_back(cur);
            cur = tree.parent[cur];
        }
        for (int idx = static_cast<int>(path.size()) - 1; idx >= 0; --idx) {
            reroot_to_child(path[idx]);
        }
    }

    // Optimize branch length between u_view and v_view (and return best log-likelihood)
    double optimize_edge(NodeView u_view, NodeView v_view, double init_t, int max_iter, double* out_ll = nullptr) {
        // Ensure if one is leaf, u_view is leaf and v_view is internal
        if (v_view.node_id >= 0 && v_view.node_id < N) {
            std::swap(u_view, v_view);
        }
        const bool u_is_leaf = (u_view.node_id >= 0 && u_view.node_id < N);
        const uint8_t* u_tip_row = u_is_leaf ? &aln.tip_states[static_cast<size_t>(u_view.node_id) * P] : nullptr;

        const int loc_S = S;
        const int loc_KS = KS;
        const float* pi_f = model.pi_f.data();

        // Partition sites into constant-contribution sites (one side gap) and active sites (both non-gap)
        double const_ll = 0.0;
        std::vector<int> active_sites;
        active_sites.reserve(P);

        for (int p = 0; p < P; ++p) {
            bool gu = u_is_leaf ? (u_tip_row[p] == GAP_STATE) : (u_view.gap[p] != 0);
            bool gv = (v_view.gap[p] != 0);
            if (gu && gv) continue;
            if (!gu && !gv) {
                active_sites.push_back(p);
                continue;
            }
            // Exactly one side is non-gap: site likelihood is independent of branch length t
            double w = aln.pattern_weights[p];
            if (gu && !gv) {
                const float* cv = v_view.clv + static_cast<size_t>(p) * loc_KS;
                double sum = 0.0;
                for (int k = 0; k < 4; ++k) {
                    const float* cvk = cv + k * loc_S;
                    for (int j = 0; j < loc_S; ++j) sum += pi_f[j] * cvk[j];
                }
                sum *= 0.25;
                const_ll += w * (static_cast<double>(v_view.scale[p]) + std::log(std::max(1e-300, sum)));
            } else {
                // !gu && gv
                if (u_is_leaf) {
                    uint8_t code = u_tip_row[p];
                    double sum = 0.0;
                    if (code < loc_S) {
                        sum = model.pi[code];
                    } else {
                        uint32_t mask = aln.tip_mask[code];
                        for (int i = 0; i < loc_S; ++i) {
                            if (mask & (1u << i)) sum += model.pi[i];
                        }
                    }
                    const_ll += w * std::log(std::max(1e-300, sum));
                } else {
                    const float* cu = u_view.clv + static_cast<size_t>(p) * loc_KS;
                    double sum = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        const float* cuk = cu + k * loc_S;
                        for (int i = 0; i < loc_S; ++i) sum += pi_f[i] * cuk[i];
                    }
                    sum *= 0.25;
                    const_ll += w * (static_cast<double>(u_view.scale[p]) + std::log(std::max(1e-300, sum)));
                }
            }
        }

        const int num_active = static_cast<int>(active_sites.size());
        if (num_active == 0) {
            if (out_ll) *out_ll = const_ll;
            return std::clamp(init_t, 1e-6, 5.0);
        }

        const bool run_par = (!omp_in_parallel() && num_active >= 256);

        // If both u and v are internal nodes, precompute eigen-projected product a[idx * KS + k * S + m]
        if (!u_is_leaf) {
            const float* Vinv_f = model.Vinv_f.data();
            alignas(32) float VinvT[400];
            if (loc_S == 20) {
                for (int m = 0; m < 20; ++m) {
                    for (int i = 0; i < 20; ++i) {
                        VinvT[i * 20 + m] = Vinv_f[m * 20 + i];
                    }
                }
            }
            #pragma omp parallel for schedule(static) if (run_par)
            for (int idx = 0; idx < num_active; ++idx) {
                int p = active_sites[idx];
                const float* cu = u_view.clv + static_cast<size_t>(p) * loc_KS;
                const float* cv = v_view.clv + static_cast<size_t>(p) * loc_KS;
                float* dst = &eigen_proj_buf[static_cast<size_t>(idx) * loc_KS];
                if (loc_S == 4) {
                    for (int k = 0; k < 4; ++k) {
                        const float* uk = cu + k * 4;
                        const float* vk = cv + k * 4;
                        for (int m = 0; m < 4; ++m) {
                            const float* vm = Vinv_f + m * 4;
                            float tu = vm[0] * uk[0] + vm[1] * uk[1] + vm[2] * uk[2] + vm[3] * uk[3];
                            float tv = vm[0] * vk[0] + vm[1] * vk[1] + vm[2] * vk[2] + vm[3] * vk[3];
                            dst[k * 4 + m] = tu * tv;
                        }
                    }
                } else {
                    for (int k = 0; k < 4; ++k) {
                        const float* uk = cu + k * 20;
                        const float* vk = cv + k * 20;
                        alignas(32) float tu[20];
                        alignas(32) float tv[20];
                        float u0 = uk[0], v0 = vk[0];
                        #pragma omp simd
                        for (int m = 0; m < 20; ++m) {
                            tu[m] = u0 * VinvT[m];
                            tv[m] = v0 * VinvT[m];
                        }
                        for (int i = 1; i < 20; ++i) {
                            float ui = uk[i], vi = vk[i];
                            const float* vt_row = VinvT + i * 20;
                            #pragma omp simd
                            for (int m = 0; m < 20; ++m) {
                                tu[m] += ui * vt_row[m];
                                tv[m] += vi * vt_row[m];
                            }
                        }
                        float* dst_k = dst + k * 20;
                        #pragma omp simd
                        for (int m = 0; m < 20; ++m) {
                            dst_k[m] = tu[m] * tv[m];
                        }
                    }
                }
            }
        }

        auto evaluate_t = [&](double t, double& ll_out, double& d1_out, double& d2_out, bool want_derivs) {
            t = std::clamp(t, 1e-6, 5.0);
            double total_ll = const_ll;
            double total_d1 = 0.0;
            double total_d2 = 0.0;

            if (!u_is_leaf) {
                float E0[80], E1[80], E2[80];
                for (int k = 0; k < 4; ++k) {
                    double r = model.gamma_rates[k];
                    double rt = r * t;
                    for (int m = 0; m < loc_S; ++m) {
                        double lr = model.evals[m] * r;
                        double e0 = std::exp(model.evals[m] * rt);
                        E0[k * loc_S + m] = static_cast<float>(e0);
                        if (want_derivs) {
                            double e1 = lr * e0;
                            E1[k * loc_S + m] = static_cast<float>(e1);
                            E2[k * loc_S + m] = static_cast<float>(lr * e1);
                        }
                    }
                }

                #pragma omp parallel for reduction(+:total_ll,total_d1,total_d2) schedule(static) if (run_par)
                for (int idx = 0; idx < num_active; ++idx) {
                    int p = active_sites[idx];
                    const float* a_ptr = &eigen_proj_buf[static_cast<size_t>(idx) * loc_KS];
                    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
                    if (!want_derivs) {
                        #pragma omp simd reduction(+:f0)
                        for (int i = 0; i < loc_KS; ++i) f0 += a_ptr[i] * E0[i];
                    } else {
                        #pragma omp simd reduction(+:f0,f1,f2)
                        for (int i = 0; i < loc_KS; ++i) {
                            float a = a_ptr[i];
                            f0 += a * E0[i];
                            f1 += a * E1[i];
                            f2 += a * E2[i];
                        }
                    }
                    double F0 = std::max(1e-30, 0.25 * static_cast<double>(f0));
                    double w = aln.pattern_weights[p];
                    double sc = static_cast<double>(u_view.scale[p]) + static_cast<double>(v_view.scale[p]);
                    total_ll += w * (sc + std::log(F0));
                    if (want_derivs) {
                        double inv_F0 = 1.0 / F0;
                        double r1 = (0.25 * static_cast<double>(f1)) * inv_F0;
                        double r2 = (0.25 * static_cast<double>(f2)) * inv_F0;
                        total_d1 += w * r1;
                        total_d2 += w * (r2 - r1 * r1);
                    }
                }
            } else {
                // u is leaf, v is internal
                float P0[4 * 400], P1[4 * 400], P2[4 * 400];
                if (want_derivs) {
                    model.compute_P_derivs(t, P0, P1, P2);
                } else {
                    model.compute_P(t, P0);
                }
                int num_codes = aln.num_tip_codes;
                std::vector<float> W0(static_cast<size_t>(num_codes) * loc_KS);
                std::vector<float> W1, W2;
                if (want_derivs) {
                    W1.resize(static_cast<size_t>(num_codes) * loc_KS);
                    W2.resize(static_cast<size_t>(num_codes) * loc_KS);
                }
                for (int code = 0; code < num_codes; ++code) {
                    float* w0 = &W0[static_cast<size_t>(code) * loc_KS];
                    float* w1 = want_derivs ? &W1[static_cast<size_t>(code) * loc_KS] : nullptr;
                    float* w2 = want_derivs ? &W2[static_cast<size_t>(code) * loc_KS] : nullptr;
                    if (code < loc_S) {
                        float pic = pi_f[code];
                        for (int k = 0; k < 4; ++k) {
                            const float* p0_row = P0 + k * loc_S * loc_S + code * loc_S;
                            for (int j = 0; j < loc_S; ++j) w0[k * loc_S + j] = pic * p0_row[j];
                            if (want_derivs) {
                                const float* p1_row = P1 + k * loc_S * loc_S + code * loc_S;
                                const float* p2_row = P2 + k * loc_S * loc_S + code * loc_S;
                                for (int j = 0; j < loc_S; ++j) {
                                    w1[k * loc_S + j] = pic * p1_row[j];
                                    w2[k * loc_S + j] = pic * p2_row[j];
                                }
                            }
                        }
                    } else {
                        uint32_t mask = aln.tip_mask[code];
                        for (int k = 0; k < 4; ++k) {
                            for (int j = 0; j < loc_S; ++j) {
                                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                                for (int i = 0; i < loc_S; ++i) {
                                    if (mask & (1u << i)) {
                                        float pii = pi_f[i];
                                        s0 += pii * P0[k * loc_S * loc_S + i * loc_S + j];
                                        if (want_derivs) {
                                            s1 += pii * P1[k * loc_S * loc_S + i * loc_S + j];
                                            s2 += pii * P2[k * loc_S * loc_S + i * loc_S + j];
                                        }
                                    }
                                }
                                w0[k * loc_S + j] = s0;
                                if (want_derivs) {
                                    w1[k * loc_S + j] = s1;
                                    w2[k * loc_S + j] = s2;
                                }
                            }
                        }
                    }
                }

                #pragma omp parallel for reduction(+:total_ll,total_d1,total_d2) schedule(static) if (run_par)
                for (int idx = 0; idx < num_active; ++idx) {
                    int p = active_sites[idx];
                    uint8_t code = u_tip_row[p];
                    const float* cv = v_view.clv + static_cast<size_t>(p) * loc_KS;
                    const float* w0 = &W0[static_cast<size_t>(code) * loc_KS];
                    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
                    if (!want_derivs) {
                        #pragma omp simd reduction(+:f0)
                        for (int i = 0; i < loc_KS; ++i) f0 += w0[i] * cv[i];
                    } else {
                        const float* w1 = &W1[static_cast<size_t>(code) * loc_KS];
                        const float* w2 = &W2[static_cast<size_t>(code) * loc_KS];
                        #pragma omp simd reduction(+:f0,f1,f2)
                        for (int i = 0; i < loc_KS; ++i) {
                            float c = cv[i];
                            f0 += w0[i] * c;
                            f1 += w1[i] * c;
                            f2 += w2[i] * c;
                        }
                    }
                    double F0 = std::max(1e-30, 0.25 * static_cast<double>(f0));
                    double w = aln.pattern_weights[p];
                    total_ll += w * (static_cast<double>(v_view.scale[p]) + std::log(F0));
                    if (want_derivs) {
                        double inv_F0 = 1.0 / F0;
                        double r1 = (0.25 * static_cast<double>(f1)) * inv_F0;
                        double r2 = (0.25 * static_cast<double>(f2)) * inv_F0;
                        total_d1 += w * r1;
                        total_d2 += w * (r2 - r1 * r1);
                    }
                }
            }
            ll_out = total_ll;
            d1_out = total_d1;
            d2_out = total_d2;
        };

        double t = std::clamp(init_t, 1e-6, 5.0);
        double best_t = t;
        double best_ll = -1e300;
        double d1 = 0.0, d2 = 0.0;

        if (max_iter <= 0) {
            evaluate_t(t, best_ll, d1, d2, false);
            if (out_ll) *out_ll = best_ll;
            return best_t;
        }

        evaluate_t(t, best_ll, d1, d2, true);

        for (int iter = 0; iter < max_iter; ++iter) {
            if (std::fabs(d1) < 1e-4) break;
            double step = 0.0;
            if (d2 < -1e-9) {
                step = -d1 / d2;
            } else {
                step = (d1 > 0.0) ? (0.5 * t + 0.01) : (-0.5 * t);
            }
            double max_step = std::max(0.15, 1.5 * t);
            step = std::clamp(step, -max_step, max_step);
            double t_new = std::clamp(t + step, 1e-6, 5.0);
            if (std::fabs(t_new - t) < 1e-6) break;

            double ll_new = 0.0, d1_new = 0.0, d2_new = 0.0;
            evaluate_t(t_new, ll_new, d1_new, d2_new, true);

            // Backtracking if Newton step overshot
            int bt = 0;
            while (ll_new < best_ll && bt < 5) {
                t_new = 0.5 * (t + t_new);
                evaluate_t(t_new, ll_new, d1_new, d2_new, true);
                bt++;
            }

            if (ll_new > best_ll) {
                double diff_t = std::fabs(t_new - t);
                double diff_ll = ll_new - best_ll;
                t = best_t = t_new;
                best_ll = ll_new;
                d1 = d1_new;
                d2 = d2_new;
                if (diff_t < 1e-5 || diff_ll < 1e-4) break;
            } else {
                break;
            }
        }

        if (out_ll) *out_ll = best_ll;
        return best_t;
    }

    // Compute current tree log-likelihood at tree.root
    double compute_tree_lnL() {
        int R = tree.root;
        int c0 = tree.children[R][0];
        int c1 = tree.children[R][1];
        int c2 = tree.children[R][2];
        compute_combined_clv(
            get_view(c0), tree.parent_len[c0],
            get_view(c1), tree.parent_len[c1],
            temp_clvs[0].clv.data(), temp_clvs[0].scale.data(), temp_clvs[0].gap.data()
        );
        double ll = 0.0;
        optimize_edge(get_temp_view(0), get_view(c2), tree.parent_len[c2], 0, &ll);
        return ll;
    }

    // Optimize all branch lengths and optionally perform NNI moves across the entire tree
    double sweep_branches_and_nni(bool do_nni, int branch_iters, int& out_nni_swaps) {
        out_nni_swaps = 0;
        // Collect pre-order list of internal nodes
        std::vector<int> internal_nodes;
        internal_nodes.reserve(N - 2);
        std::vector<int> stack = {tree.root};
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            internal_nodes.push_back(u);
            for (int i = 0; i < tree.deg[u]; ++i) {
                int c = tree.children[u][i];
                if (c >= N) stack.push_back(c);
            }
        }

        double current_ll = -1e300;

        for (int v : internal_nodes) {
            move_virtual_root_to(v);
            // Optimize leaf branches incident to v first
            for (int i = 0; i < 3; ++i) {
                int c = tree.children[v][i];
                if (c < N) {
                    int o0 = tree.children[v][(i + 1) % 3];
                    int o1 = tree.children[v][(i + 2) % 3];
                    compute_combined_clv(
                        get_view(o0), tree.parent_len[o0],
                        get_view(o1), tree.parent_len[o1],
                        temp_clvs[0].clv.data(), temp_clvs[0].scale.data(), temp_clvs[0].gap.data()
                    );
                    tree.parent_len[c] = optimize_edge(
                        get_temp_view(0), get_view(c), tree.parent_len[c], branch_iters, &current_ll
                    );
                }
            }

            // Now consider each internal neighbor u of v
            for (int i = 0; i < 3; ++i) {
                int u = tree.children[v][i];
                if (u < N) continue;

                int c = tree.children[v][(i + 1) % 3];
                int d = tree.children[v][(i + 2) % 3];
                int a = tree.children[u][0];
                int b = tree.children[u][1];

                // Combine (c, d) into temp_clvs[0] representing v's side of edge (u, v)
                compute_combined_clv(
                    get_view(c), tree.parent_len[c],
                    get_view(d), tree.parent_len[d],
                    temp_clvs[0].clv.data(), temp_clvs[0].scale.data(), temp_clvs[0].gap.data()
                );

                // Optimize central branch (u, v)
                double t_uv = optimize_edge(
                    get_view(u), get_temp_view(0), tree.parent_len[u], branch_iters, &current_ll
                );
                tree.parent_len[u] = t_uv;

                if (!do_nni) continue;

                // Quartet around (u, v) is ((a, b), (c, d)).
                // Test NNI Swap 1: ((a, c), (b, d))
                double tc_1 = tree.parent_len[c];
                double tb_1 = tree.parent_len[b];
                compute_combined_clv(
                    get_view(a), tree.parent_len[a],
                    get_view(c), tc_1,
                    temp_clvs[1].clv.data(), temp_clvs[1].scale.data(), temp_clvs[1].gap.data()
                );
                compute_combined_clv(
                    get_view(b), tb_1,
                    get_view(d), tree.parent_len[d],
                    temp_clvs[2].clv.data(), temp_clvs[2].scale.data(), temp_clvs[2].gap.data()
                );
                double ll_swap1 = -1e300;
                double t_swap1 = optimize_edge(get_temp_view(1), get_temp_view(2), t_uv, branch_iters, &ll_swap1);

                if (branch_iters >= 2 && ll_swap1 > current_ll - 3.5) {
                    // Refine the two swapped branches (c and b) and central branch for Swap 1
                    compute_combined_clv(
                        get_temp_view(2), t_swap1,
                        get_view(a), tree.parent_len[a],
                        temp_clvs[5].clv.data(), temp_clvs[5].scale.data(), temp_clvs[5].gap.data()
                    );
                    tc_1 = optimize_edge(get_temp_view(5), get_view(c), tc_1, 2);
                    compute_combined_clv(
                        get_view(a), tree.parent_len[a],
                        get_view(c), tc_1,
                        temp_clvs[1].clv.data(), temp_clvs[1].scale.data(), temp_clvs[1].gap.data()
                    );
                    compute_combined_clv(
                        get_temp_view(1), t_swap1,
                        get_view(d), tree.parent_len[d],
                        temp_clvs[5].clv.data(), temp_clvs[5].scale.data(), temp_clvs[5].gap.data()
                    );
                    tb_1 = optimize_edge(get_temp_view(5), get_view(b), tb_1, 2);
                    compute_combined_clv(
                        get_view(b), tb_1,
                        get_view(d), tree.parent_len[d],
                        temp_clvs[2].clv.data(), temp_clvs[2].scale.data(), temp_clvs[2].gap.data()
                    );
                    t_swap1 = optimize_edge(get_temp_view(1), get_temp_view(2), t_swap1, 2, &ll_swap1);
                }

                // Test NNI Swap 2: ((a, d), (b, c))
                double td_2 = tree.parent_len[d];
                double tb_2 = tree.parent_len[b];
                compute_combined_clv(
                    get_view(a), tree.parent_len[a],
                    get_view(d), td_2,
                    temp_clvs[3].clv.data(), temp_clvs[3].scale.data(), temp_clvs[3].gap.data()
                );
                compute_combined_clv(
                    get_view(b), tb_2,
                    get_view(c), tree.parent_len[c],
                    temp_clvs[4].clv.data(), temp_clvs[4].scale.data(), temp_clvs[4].gap.data()
                );
                double ll_swap2 = -1e300;
                double t_swap2 = optimize_edge(get_temp_view(3), get_temp_view(4), t_uv, branch_iters, &ll_swap2);

                if (branch_iters >= 2 && ll_swap2 > current_ll - 3.5) {
                    // Refine the two swapped branches (d and b) and central branch for Swap 2
                    compute_combined_clv(
                        get_temp_view(4), t_swap2,
                        get_view(a), tree.parent_len[a],
                        temp_clvs[5].clv.data(), temp_clvs[5].scale.data(), temp_clvs[5].gap.data()
                    );
                    td_2 = optimize_edge(get_temp_view(5), get_view(d), td_2, 2);
                    compute_combined_clv(
                        get_view(a), tree.parent_len[a],
                        get_view(d), td_2,
                        temp_clvs[3].clv.data(), temp_clvs[3].scale.data(), temp_clvs[3].gap.data()
                    );
                    compute_combined_clv(
                        get_temp_view(3), t_swap2,
                        get_view(c), tree.parent_len[c],
                        temp_clvs[5].clv.data(), temp_clvs[5].scale.data(), temp_clvs[5].gap.data()
                    );
                    tb_2 = optimize_edge(get_temp_view(5), get_view(b), tb_2, 2);
                    compute_combined_clv(
                        get_view(b), tb_2,
                        get_view(c), tree.parent_len[c],
                        temp_clvs[4].clv.data(), temp_clvs[4].scale.data(), temp_clvs[4].gap.data()
                    );
                    t_swap2 = optimize_edge(get_temp_view(3), get_temp_view(4), t_swap2, 2, &ll_swap2);
                }

                if (ll_swap1 > current_ll + 1e-4 && ll_swap1 >= ll_swap2) {
                    // Apply Swap 1: u gets (a, c), v gets (u, b, d)
                    tree.children[u] = {a, c, -1};
                    tree.parent[c] = u;
                    tree.parent_len[c] = tc_1;
                    tree.children[v][i] = u;
                    tree.children[v][(i + 1) % 3] = b;
                    tree.children[v][(i + 2) % 3] = d;
                    tree.parent[b] = v;
                    tree.parent_len[b] = tb_1;
                    tree.parent_len[u] = t_swap1;

                    std::memcpy(node_clv(u), temp_clvs[1].clv.data(), static_cast<size_t>(P) * KS * sizeof(float));
                    std::memcpy(node_scale(u), temp_clvs[1].scale.data(), static_cast<size_t>(P) * sizeof(float));
                    std::memcpy(node_gap(u), temp_clvs[1].gap.data(), static_cast<size_t>(P) * sizeof(uint8_t));
                    current_ll = ll_swap1;
                    out_nni_swaps++;
                } else if (ll_swap2 > current_ll + 1e-4 && ll_swap2 > ll_swap1) {
                    // Apply Swap 2: u gets (a, d), v gets (u, c, b)
                    tree.children[u] = {a, d, -1};
                    tree.parent[d] = u;
                    tree.parent_len[d] = td_2;
                    tree.children[v][i] = u;
                    tree.children[v][(i + 1) % 3] = c;
                    tree.children[v][(i + 2) % 3] = b;
                    tree.parent[b] = v;
                    tree.parent_len[b] = tb_2;
                    tree.parent_len[u] = t_swap2;

                    std::memcpy(node_clv(u), temp_clvs[3].clv.data(), static_cast<size_t>(P) * KS * sizeof(float));
                    std::memcpy(node_scale(u), temp_clvs[3].scale.data(), static_cast<size_t>(P) * sizeof(float));
                    std::memcpy(node_gap(u), temp_clvs[3].gap.data(), static_cast<size_t>(P) * sizeof(uint8_t));
                    current_ll = ll_swap2;
                    out_nni_swaps++;
                }
            }
        }
        return current_ll;
    }

    // Compute combined CLV restricted only to active SPR site patterns spr_sites
    void compute_combined_clv_subset(
        const NodeView& v0, double t0,
        const NodeView& v1, double t1,
        float* __restrict__ out_clv,
        float* __restrict__ out_scale,
        uint8_t* __restrict__ out_gap,
        const std::vector<int>& spr_sites) const
    {
        alignas(32) float P0[4 * 400];
        alignas(32) float P1[4 * 400];
        alignas(32) float P0T[4 * 400];
        alignas(32) float P1T[4 * 400];
        model.compute_P(t0, P0);
        model.compute_P(t1, P1);

        const bool is_leaf0 = (v0.node_id >= 0 && v0.node_id < N);
        const bool is_leaf1 = (v1.node_id >= 0 && v1.node_id < N);

        std::vector<float> tip_table0, tip_table1;
        const uint8_t* tip_row0 = nullptr;
        const uint8_t* tip_row1 = nullptr;

        if (is_leaf0) {
            build_tip_table(P0, tip_table0);
            tip_row0 = &aln.tip_states[static_cast<size_t>(v0.node_id) * P];
        } else if (S == 20) {
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 20; ++i) {
                    for (int j = 0; j < 20; ++j) {
                        P0T[k * 400 + j * 20 + i] = P0[k * 400 + i * 20 + j];
                    }
                }
            }
        }
        if (is_leaf1) {
            build_tip_table(P1, tip_table1);
            tip_row1 = &aln.tip_states[static_cast<size_t>(v1.node_id) * P];
        } else if (S == 20) {
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 20; ++i) {
                    for (int j = 0; j < 20; ++j) {
                        P1T[k * 400 + j * 20 + i] = P1[k * 400 + i * 20 + j];
                    }
                }
            }
        }

        const int loc_S = S;
        const int loc_KS = KS;
        const int num_sites = static_cast<int>(spr_sites.size());
        const bool run_par = (!omp_in_parallel() && num_sites >= 256);

        #pragma omp parallel for schedule(static) if (run_par)
        for (int s_idx = 0; s_idx < num_sites; ++s_idx) {
            int p = spr_sites[s_idx];
            bool g0 = is_leaf0 ? (tip_row0[p] == GAP_STATE) : (v0.gap[p] != 0);
            bool g1 = is_leaf1 ? (tip_row1[p] == GAP_STATE) : (v1.gap[p] != 0);

            if (g0 && g1) {
                out_gap[p] = 1;
                out_scale[p] = 0.0f;
                continue;
            }
            out_gap[p] = 0;

            alignas(32) float msg0_buf[80];
            alignas(32) float msg1_buf[80];
            const float* m0 = nullptr;
            const float* m1 = nullptr;

            if (!g0) {
                if (is_leaf0) {
                    m0 = &tip_table0[static_cast<size_t>(tip_row0[p]) * loc_KS];
                } else {
                    const float* c0 = v0.clv + static_cast<size_t>(p) * loc_KS;
                    if (loc_S == 4) {
                        for (int k = 0; k < 4; ++k) {
                            const float* Pk = P0 + k * 16;
                            const float* ck = c0 + k * 4;
                            float c_0 = ck[0], c_1 = ck[1], c_2 = ck[2], c_3 = ck[3];
                            msg0_buf[k * 4 + 0] = Pk[0] * c_0 + Pk[1] * c_1 + Pk[2] * c_2 + Pk[3] * c_3;
                            msg0_buf[k * 4 + 1] = Pk[4] * c_0 + Pk[5] * c_1 + Pk[6] * c_2 + Pk[7] * c_3;
                            msg0_buf[k * 4 + 2] = Pk[8] * c_0 + Pk[9] * c_1 + Pk[10] * c_2 + Pk[11] * c_3;
                            msg0_buf[k * 4 + 3] = Pk[12] * c_0 + Pk[13] * c_1 + Pk[14] * c_2 + Pk[15] * c_3;
                        }
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            const float* PTk = P0T + k * 400;
                            const float* ck = c0 + k * 20;
                            float* dst = msg0_buf + k * 20;
                            float c_0 = ck[0];
                            #pragma omp simd
                            for (int i = 0; i < 20; ++i) dst[i] = c_0 * PTk[i];
                            for (int j = 1; j < 20; ++j) {
                                float cj = ck[j];
                                const float* PTrow = PTk + j * 20;
                                #pragma omp simd
                                for (int i = 0; i < 20; ++i) dst[i] += cj * PTrow[i];
                            }
                        }
                    }
                    m0 = msg0_buf;
                }
            }

            if (!g1) {
                if (is_leaf1) {
                    m1 = &tip_table1[static_cast<size_t>(tip_row1[p]) * loc_KS];
                } else {
                    const float* c1 = v1.clv + static_cast<size_t>(p) * loc_KS;
                    if (loc_S == 4) {
                        for (int k = 0; k < 4; ++k) {
                            const float* Pk = P1 + k * 16;
                            const float* ck = c1 + k * 4;
                            float c_0 = ck[0], c_1 = ck[1], c_2 = ck[2], c_3 = ck[3];
                            msg1_buf[k * 4 + 0] = Pk[0] * c_0 + Pk[1] * c_1 + Pk[2] * c_2 + Pk[3] * c_3;
                            msg1_buf[k * 4 + 1] = Pk[4] * c_0 + Pk[5] * c_1 + Pk[6] * c_2 + Pk[7] * c_3;
                            msg1_buf[k * 4 + 2] = Pk[8] * c_0 + Pk[9] * c_1 + Pk[10] * c_2 + Pk[11] * c_3;
                            msg1_buf[k * 4 + 3] = Pk[12] * c_0 + Pk[13] * c_1 + Pk[14] * c_2 + Pk[15] * c_3;
                        }
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            const float* PTk = P1T + k * 400;
                            const float* ck = c1 + k * 20;
                            float* dst = msg1_buf + k * 20;
                            float c_0 = ck[0];
                            #pragma omp simd
                            for (int i = 0; i < 20; ++i) dst[i] = c_0 * PTk[i];
                            for (int j = 1; j < 20; ++j) {
                                float cj = ck[j];
                                const float* PTrow = PTk + j * 20;
                                #pragma omp simd
                                for (int i = 0; i < 20; ++i) dst[i] += cj * PTrow[i];
                            }
                        }
                    }
                    m1 = msg1_buf;
                }
            }

            float* dst_p = out_clv + static_cast<size_t>(p) * loc_KS;
            float sc0 = (is_leaf0 || g0) ? 0.0f : v0.scale[p];
            float sc1 = (is_leaf1 || g1) ? 0.0f : v1.scale[p];

            if (g0) {
                std::memcpy(dst_p, m1, loc_KS * sizeof(float));
                out_scale[p] = sc1;
            } else if (g1) {
                std::memcpy(dst_p, m0, loc_KS * sizeof(float));
                out_scale[p] = sc0;
            } else {
                float max_v = 0.0f;
                for (int idx = 0; idx < loc_KS; ++idx) {
                    float val = m0[idx] * m1[idx];
                    dst_p[idx] = val;
                    if (val > max_v) max_v = val;
                }
                float sc = sc0 + sc1;
                if (max_v < 1e-4f && max_v > 0.0f) {
                    float inv_m = 1.0f / max_v;
                    for (int idx = 0; idx < loc_KS; ++idx) dst_p[idx] *= inv_m;
                    sc += std::log(max_v);
                }
                out_scale[p] = sc;
            }
        }
    }

    // Build 3-point outgoing transition vectors Wp[c][s_idx * KS + k * S + i] = 0.25 * pi[i] * sum_j P(tp_c)[k,i,j] * L_p(pat, k, j)
    void build_spr_wp(
        const NodeView& p_view,
        const std::vector<int>& spr_sites,
        const double tp_vals[3])
    {
        const bool p_is_leaf = (p_view.node_id >= 0 && p_view.node_id < N);
        const uint8_t* p_tip_row = p_is_leaf ? &aln.tip_states[static_cast<size_t>(p_view.node_id) * P] : nullptr;
        const int num_sites = static_cast<int>(spr_sites.size());
        const int loc_S = S;
        const int loc_KS = KS;
        const float* pi_f = model.pi_f.data();

        for (int c = 0; c < 3; ++c) {
            alignas(32) float P_mat[4 * 400];
            alignas(32) float M_T[4 * 400];
            model.compute_P(tp_vals[c], P_mat);
            // Scale rows by 0.25 * pi_f[i]
            for (int k = 0; k < 4; ++k) {
                float* Pk = P_mat + k * loc_S * loc_S;
                for (int i = 0; i < loc_S; ++i) {
                    float w_pi = 0.25f * pi_f[i];
                    for (int j = 0; j < loc_S; ++j) {
                        Pk[i * loc_S + j] *= w_pi;
                    }
                }
            }
            float* Wp_c = &spr_wp_buf[static_cast<size_t>(c) * P * loc_KS];
            if (p_is_leaf) {
                std::vector<float> tip_tbl;
                build_tip_table(P_mat, tip_tbl);
                for (int s_idx = 0; s_idx < num_sites; ++s_idx) {
                    int pat = spr_sites[s_idx];
                    uint8_t code = p_tip_row[pat];
                    std::memcpy(
                        Wp_c + static_cast<size_t>(s_idx) * loc_KS,
                        &tip_tbl[static_cast<size_t>(code) * loc_KS],
                        loc_KS * sizeof(float)
                    );
                }
            } else {
                if (loc_S == 20) {
                    for (int k = 0; k < 4; ++k) {
                        for (int i = 0; i < 20; ++i) {
                            for (int j = 0; j < 20; ++j) {
                                M_T[k * 400 + j * 20 + i] = P_mat[k * 400 + i * 20 + j];
                            }
                        }
                    }
                }
                const bool run_par = (!omp_in_parallel() && num_sites >= 256);
                #pragma omp parallel for schedule(static) if (run_par)
                for (int s_idx = 0; s_idx < num_sites; ++s_idx) {
                    int pat = spr_sites[s_idx];
                    const float* cp = p_view.clv + static_cast<size_t>(pat) * loc_KS;
                    float* dst_site = Wp_c + static_cast<size_t>(s_idx) * loc_KS;
                    if (loc_S == 4) {
                        for (int k = 0; k < 4; ++k) {
                            const float* Pk = P_mat + k * 16;
                            const float* ck = cp + k * 4;
                            float c_0 = ck[0], c_1 = ck[1], c_2 = ck[2], c_3 = ck[3];
                            dst_site[k * 4 + 0] = Pk[0] * c_0 + Pk[1] * c_1 + Pk[2] * c_2 + Pk[3] * c_3;
                            dst_site[k * 4 + 1] = Pk[4] * c_0 + Pk[5] * c_1 + Pk[6] * c_2 + Pk[7] * c_3;
                            dst_site[k * 4 + 2] = Pk[8] * c_0 + Pk[9] * c_1 + Pk[10] * c_2 + Pk[11] * c_3;
                            dst_site[k * 4 + 3] = Pk[12] * c_0 + Pk[13] * c_1 + Pk[14] * c_2 + Pk[15] * c_3;
                        }
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            const float* MTk = M_T + k * 400;
                            const float* ck = cp + k * 20;
                            float* dst = dst_site + k * 20;
                            float c_0 = ck[0];
                            #pragma omp simd
                            for (int i = 0; i < 20; ++i) dst[i] = c_0 * MTk[i];
                            for (int j = 1; j < 20; ++j) {
                                float cj = ck[j];
                                const float* MTrow = MTk + j * 20;
                                #pragma omp simd
                                for (int i = 0; i < 20; ++i) dst[i] += cj * MTrow[i];
                            }
                        }
                    }
                }
            }
        }
    }

    // Fused evaluation of splitting candidate edge (x, y) into (tx, ty) and attaching p (via Wp0, Wp1, Wp2) on spr_sites
    double eval_split_spr(
        const NodeView& x_side_view, double tx,
        const NodeView& y_view, double ty,
        const std::vector<int>& spr_sites,
        double p_scale_total,
        const double tp_vals[3],
        double& out_best_tp) const
    {
        alignas(32) float P0[4 * 400];
        alignas(32) float P1[4 * 400];
        alignas(32) float P0T[4 * 400];
        alignas(32) float P1T[4 * 400];

        const bool same_t = (std::fabs(tx - ty) < 1e-12);
        model.compute_P(tx, P0);
        if (same_t) {
            std::memcpy(P1, P0, 4 * S * S * sizeof(float));
        } else {
            model.compute_P(ty, P1);
        }

        const bool y_is_leaf = (y_view.node_id >= 0 && y_view.node_id < N);
        std::vector<float> tip_table_y;
        const uint8_t* tip_row_y = nullptr;

        if (S == 20) {
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 20; ++i) {
                    for (int j = 0; j < 20; ++j) {
                        P0T[k * 400 + j * 20 + i] = P0[k * 400 + i * 20 + j];
                    }
                }
            }
        }
        if (y_is_leaf) {
            build_tip_table(P1, tip_table_y);
            tip_row_y = &aln.tip_states[static_cast<size_t>(y_view.node_id) * P];
        } else if (S == 20) {
            if (same_t) {
                std::memcpy(P1T, P0T, sizeof(P0T));
            } else {
                for (int k = 0; k < 4; ++k) {
                    for (int i = 0; i < 20; ++i) {
                        for (int j = 0; j < 20; ++j) {
                            P1T[k * 400 + j * 20 + i] = P1[k * 400 + i * 20 + j];
                        }
                    }
                }
            }
        }

        const int loc_S = S;
        const int loc_KS = KS;
        const int num_sites = static_cast<int>(spr_sites.size());
        const bool run_par = (!omp_in_parallel() && num_sites >= 256);

        const float* Wp0 = &spr_wp_buf[0];
        const float* Wp1 = &spr_wp_buf[static_cast<size_t>(P) * loc_KS];
        const float* Wp2 = &spr_wp_buf[static_cast<size_t>(2) * P * loc_KS];

        double ll0 = p_scale_total;
        double ll1 = p_scale_total;
        double ll2 = p_scale_total;

        #pragma omp parallel for reduction(+:ll0,ll1,ll2) schedule(static) if (run_par)
        for (int s_idx = 0; s_idx < num_sites; ++s_idx) {
            int pat = spr_sites[s_idx];
            bool gx = (x_side_view.gap[pat] != 0);
            bool gy = y_is_leaf ? (tip_row_y[pat] == GAP_STATE) : (y_view.gap[pat] != 0);

            alignas(32) float msg0_buf[80];
            alignas(32) float msg1_buf[80];
            alignas(32) float mid_buf[80];
            const float* m0 = nullptr;
            const float* m1 = nullptr;

            if (!gx) {
                const float* c0 = x_side_view.clv + static_cast<size_t>(pat) * loc_KS;
                if (loc_S == 4) {
                    for (int k = 0; k < 4; ++k) {
                        const float* Pk = P0 + k * 16;
                        const float* ck = c0 + k * 4;
                        float c_0 = ck[0], c_1 = ck[1], c_2 = ck[2], c_3 = ck[3];
                        msg0_buf[k * 4 + 0] = Pk[0] * c_0 + Pk[1] * c_1 + Pk[2] * c_2 + Pk[3] * c_3;
                        msg0_buf[k * 4 + 1] = Pk[4] * c_0 + Pk[5] * c_1 + Pk[6] * c_2 + Pk[7] * c_3;
                        msg0_buf[k * 4 + 2] = Pk[8] * c_0 + Pk[9] * c_1 + Pk[10] * c_2 + Pk[11] * c_3;
                        msg0_buf[k * 4 + 3] = Pk[12] * c_0 + Pk[13] * c_1 + Pk[14] * c_2 + Pk[15] * c_3;
                    }
                } else {
                    for (int k = 0; k < 4; ++k) {
                        const float* PTk = P0T + k * 400;
                        const float* ck = c0 + k * 20;
                        float* dst = msg0_buf + k * 20;
                        float c_0 = ck[0];
                        #pragma omp simd
                        for (int i = 0; i < 20; ++i) dst[i] = c_0 * PTk[i];
                        for (int j = 1; j < 20; ++j) {
                            float cj = ck[j];
                            const float* PTrow = PTk + j * 20;
                            #pragma omp simd
                            for (int i = 0; i < 20; ++i) dst[i] += cj * PTrow[i];
                        }
                    }
                }
                m0 = msg0_buf;
            }

            if (!gy) {
                if (y_is_leaf) {
                    m1 = &tip_table_y[static_cast<size_t>(tip_row_y[pat]) * loc_KS];
                } else {
                    const float* c1 = y_view.clv + static_cast<size_t>(pat) * loc_KS;
                    if (loc_S == 4) {
                        for (int k = 0; k < 4; ++k) {
                            const float* Pk = P1 + k * 16;
                            const float* ck = c1 + k * 4;
                            float c_0 = ck[0], c_1 = ck[1], c_2 = ck[2], c_3 = ck[3];
                            msg1_buf[k * 4 + 0] = Pk[0] * c_0 + Pk[1] * c_1 + Pk[2] * c_2 + Pk[3] * c_3;
                            msg1_buf[k * 4 + 1] = Pk[4] * c_0 + Pk[5] * c_1 + Pk[6] * c_2 + Pk[7] * c_3;
                            msg1_buf[k * 4 + 2] = Pk[8] * c_0 + Pk[9] * c_1 + Pk[10] * c_2 + Pk[11] * c_3;
                            msg1_buf[k * 4 + 3] = Pk[12] * c_0 + Pk[13] * c_1 + Pk[14] * c_2 + Pk[15] * c_3;
                        }
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            const float* PTk = P1T + k * 400;
                            const float* ck = c1 + k * 20;
                            float* dst = msg1_buf + k * 20;
                            float c_0 = ck[0];
                            #pragma omp simd
                            for (int i = 0; i < 20; ++i) dst[i] = c_0 * PTk[i];
                            for (int j = 1; j < 20; ++j) {
                                float cj = ck[j];
                                const float* PTrow = PTk + j * 20;
                                #pragma omp simd
                                for (int i = 0; i < 20; ++i) dst[i] += cj * PTrow[i];
                            }
                        }
                    }
                    m1 = msg1_buf;
                }
            }

            const float* mid_ptr = nullptr;
            float sc0 = gx ? 0.0f : x_side_view.scale[pat];
            float sc1 = (y_is_leaf || gy) ? 0.0f : y_view.scale[pat];
            float sc = sc0 + sc1;

            if (gx) {
                mid_ptr = m1;
            } else if (gy) {
                mid_ptr = m0;
            } else {
                float max_v = 0.0f;
                for (int q = 0; q < loc_KS; ++q) {
                    float val = m0[q] * m1[q];
                    mid_buf[q] = val;
                    if (val > max_v) max_v = val;
                }
                if (max_v < 1e-4f && max_v > 0.0f) {
                    float inv_m = 1.0f / max_v;
                    for (int q = 0; q < loc_KS; ++q) mid_buf[q] *= inv_m;
                    sc += std::log(max_v);
                }
                mid_ptr = mid_buf;
            }

            const float* w0 = Wp0 + static_cast<size_t>(s_idx) * loc_KS;
            const float* w1 = Wp1 + static_cast<size_t>(s_idx) * loc_KS;
            const float* w2 = Wp2 + static_cast<size_t>(s_idx) * loc_KS;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
            #pragma omp simd reduction(+:f0,f1,f2)
            for (int q = 0; q < loc_KS; ++q) {
                float mq = mid_ptr[q];
                f0 += w0[q] * mq;
                f1 += w1[q] * mq;
                f2 += w2[q] * mq;
            }

            double wt = aln.pattern_weights[pat];
            double d_sc = static_cast<double>(sc);
            ll0 += wt * (d_sc + std::log(std::max(1e-30, static_cast<double>(f0))));
            ll1 += wt * (d_sc + std::log(std::max(1e-30, static_cast<double>(f1))));
            ll2 += wt * (d_sc + std::log(std::max(1e-30, static_cast<double>(f2))));
        }

        double best_ll = ll0;
        out_best_tp = tp_vals[0];
        if (ll1 > best_ll) {
            best_ll = ll1;
            out_best_tp = tp_vals[1];
        }
        if (ll2 > best_ll) {
            best_ll = ll2;
            out_best_tp = tp_vals[2];
        }
        return best_ll;
    }

    // Top-down radius-R SPR search sweep with active-site filtering and 3-point Wp screening
    double sweep_spr(int max_radius, int& out_spr_moves) {
        out_spr_moves = 0;
        if (N <= 4 || max_radius < 2) return compute_tree_lnL();
        max_radius = std::min(max_radius, 12);

        std::vector<int> internal_nodes;
        internal_nodes.reserve(N - 2);
        std::vector<int> stack = {tree.root};
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            internal_nodes.push_back(u);
            for (int i = 0; i < tree.deg[u]; ++i) {
                int c = tree.children[u][i];
                if (c >= N) stack.push_back(c);
            }
        }

        double current_ll = compute_tree_lnL();
        std::vector<int> spr_sites;
        spr_sites.reserve(P);

        for (int u : internal_nodes) {
            move_virtual_root_to(u);
            // u is now tree.root with 3 neighbors. Try pruning each of its 3 neighbors p_idx in {0, 1, 2}
            for (int p_idx = 0; p_idx < 3; ++p_idx) {
                int p = tree.children[u][p_idx];
                int a = tree.children[u][(p_idx + 1) % 3];
                int b = tree.children[u][(p_idx + 2) % 3];

                // Compute baseline log-likelihood at u
                compute_combined_clv(
                    get_view(a), tree.parent_len[a],
                    get_view(b), tree.parent_len[b],
                    temp_clvs[0].clv.data(), temp_clvs[0].scale.data(), temp_clvs[0].gap.data()
                );
                double base_ll = 0.0;
                double t_up = optimize_edge(get_temp_view(0), get_view(p), tree.parent_len[p], 2, &base_ll);
                tree.parent_len[p] = t_up;
                current_ll = base_ll;

                // Collect active site patterns where both p and (a, b) are non-gap
                spr_sites.clear();
                const bool p_is_leaf = (p < N);
                const uint8_t* p_tip_row = p_is_leaf ? &aln.tip_states[static_cast<size_t>(p) * P] : nullptr;
                const uint8_t* p_gap_arr = p_is_leaf ? nullptr : node_gap(p);
                const float* p_scale_arr = p_is_leaf ? nullptr : node_scale(p);
                const uint8_t* ab_gap_arr = temp_clvs[0].gap.data();

                double p_scale_total = 0.0;
                for (int pat = 0; pat < P; ++pat) {
                    bool gp = p_is_leaf ? (p_tip_row[pat] == GAP_STATE) : (p_gap_arr[pat] != 0);
                    bool gab = (ab_gap_arr[pat] != 0);
                    if (!gp && !gab) {
                        spr_sites.push_back(pat);
                        if (!p_is_leaf) {
                            p_scale_total += static_cast<double>(aln.pattern_weights[pat]) * static_cast<double>(p_scale_arr[pat]);
                        }
                    }
                }

                const int num_spr_sites = static_cast<int>(spr_sites.size());
                if (num_spr_sites == 0) continue;

                // Build 3-point outgoing transition vectors Wp0 (at t_up), Wp1 (at 0.35 * t_up), Wp2 (at 2.2 * t_up + 0.01)
                const double tp_vals[3] = {
                    t_up,
                    std::clamp(0.35 * t_up, 1e-5, 5.0),
                    std::clamp(2.2 * t_up + 0.01, 1e-5, 5.0)
                };
                NodeView p_view = get_view(p);
                build_spr_wp(p_view, spr_sites, tp_vals);

                // Compute baseline active log-likelihood at u using Wp0 and temp_clvs[0]
                double base_active_ll = p_scale_total;
                const float* Wp0 = &spr_wp_buf[0];
                for (int s_idx = 0; s_idx < num_spr_sites; ++s_idx) {
                    int pat = spr_sites[s_idx];
                    const float* cab = temp_clvs[0].clv.data() + static_cast<size_t>(pat) * KS;
                    const float* w0 = Wp0 + static_cast<size_t>(s_idx) * KS;
                    float f0 = 0.0f;
                    #pragma omp simd reduction(+:f0)
                    for (int q = 0; q < KS; ++q) f0 += w0[q] * cab[q];
                    double wt = aln.pattern_weights[pat];
                    base_active_ll += wt * (static_cast<double>(temp_clvs[0].scale[pat]) + std::log(std::max(1e-30, static_cast<double>(f0))));
                }

                // Healed branch length between a and b when p is pruned
                double t_ab = std::clamp(tree.parent_len[a] + tree.parent_len[b], 1e-5, 5.0);

                // Search for regraft edge (x, y) inside a's subtree and inside b's subtree
                int best_x = -1, best_y = -1, best_side = -1;
                double best_active_ll = -1e300;
                double best_tp = t_up;
                double best_tx = 0.0, best_ty = 0.0;

                auto copy_subset_clv = [&](int dst_idx, int src_idx) {
                    float* dst_c = temp_clvs[dst_idx].clv.data();
                    float* dst_s = temp_clvs[dst_idx].scale.data();
                    uint8_t* dst_g = temp_clvs[dst_idx].gap.data();
                    const float* src_c = temp_clvs[src_idx].clv.data();
                    const float* src_s = temp_clvs[src_idx].scale.data();
                    const uint8_t* src_g = temp_clvs[src_idx].gap.data();
                    for (int s_idx = 0; s_idx < num_spr_sites; ++s_idx) {
                        int pat = spr_sites[s_idx];
                        std::memcpy(dst_c + static_cast<size_t>(pat) * KS, src_c + static_cast<size_t>(pat) * KS, KS * sizeof(float));
                        dst_s[pat] = src_s[pat];
                        dst_g[pat] = src_g[pat];
                    }
                };

                auto search_side = [&](int start_root, int other_neighbor, int side_id) {
                    if (start_root < N) return;

                    // Recursive DFS up to depth max_radius restricted to spr_sites
                    auto dfs_spr = [&](auto& self, int x, NodeView in_view, double in_len, int depth) -> void {
                        int y0 = tree.children[x][0];
                        int y1 = tree.children[x][1];

                        // 1. Combine (in_view, in_len) and (y1, parent_len[y1]) into temp_clvs[depth] on spr_sites
                        compute_combined_clv_subset(
                            in_view, in_len,
                            get_view(y1), tree.parent_len[y1],
                            temp_clvs[depth].clv.data(), temp_clvs[depth].scale.data(), temp_clvs[depth].gap.data(),
                            spr_sites
                        );
                        NodeView x_side_y0 = get_temp_view(depth);

                        if (depth >= 2) {
                            double te = tree.parent_len[y0];
                            double cand_tp = t_up;
                            double cand_ll = eval_split_spr(
                                x_side_y0, 0.5 * te, get_view(y0), 0.5 * te,
                                spr_sites, p_scale_total, tp_vals, cand_tp
                            );
                            if (cand_ll > best_active_ll) {
                                best_active_ll = cand_ll;
                                best_x = x;
                                best_y = y0;
                                best_side = side_id;
                                best_tp = cand_tp;
                                best_tx = 0.5 * te;
                                best_ty = 0.5 * te;
                                copy_subset_clv(20, depth);
                            }
                        }
                        if (depth < max_radius && y0 >= N) {
                            self(self, y0, x_side_y0, tree.parent_len[y0], depth + 1);
                        }

                        // 2. Combine (in_view, in_len) and (y0, parent_len[y0]) into temp_clvs[depth] on spr_sites
                        compute_combined_clv_subset(
                            in_view, in_len,
                            get_view(y0), tree.parent_len[y0],
                            temp_clvs[depth].clv.data(), temp_clvs[depth].scale.data(), temp_clvs[depth].gap.data(),
                            spr_sites
                        );
                        NodeView x_side_y1 = get_temp_view(depth);

                        if (depth >= 2) {
                            double te = tree.parent_len[y1];
                            double cand_tp = t_up;
                            double cand_ll = eval_split_spr(
                                x_side_y1, 0.5 * te, get_view(y1), 0.5 * te,
                                spr_sites, p_scale_total, tp_vals, cand_tp
                            );
                            if (cand_ll > best_active_ll) {
                                best_active_ll = cand_ll;
                                best_x = x;
                                best_y = y1;
                                best_side = side_id;
                                best_tp = cand_tp;
                                best_tx = 0.5 * te;
                                best_ty = 0.5 * te;
                                copy_subset_clv(20, depth);
                            }
                        }
                        if (depth < max_radius && y1 >= N) {
                            self(self, y1, x_side_y1, tree.parent_len[y1], depth + 1);
                        }
                    };

                    dfs_spr(dfs_spr, start_root, get_view(other_neighbor), t_ab, 1);
                };

                search_side(a, b, 0);
                search_side(b, a, 1);

                // If the best candidate at midpoint (0.5, 0.5) is within 3.5 lnL units of base_active_ll, also test asymmetric splits (0.2, 0.8) and (0.8, 0.2)
                if (best_x != -1 && best_active_ll > base_active_ll - 3.5) {
                    double te = tree.parent_len[best_y];
                    double cand_tp = t_up;
                    double ll_28 = eval_split_spr(
                        get_temp_view(20), 0.2 * te, get_view(best_y), 0.8 * te,
                        spr_sites, p_scale_total, tp_vals, cand_tp
                    );
                    if (ll_28 > best_active_ll) {
                        best_active_ll = ll_28;
                        best_tp = cand_tp;
                        best_tx = 0.2 * te;
                        best_ty = 0.8 * te;
                    }
                    double ll_82 = eval_split_spr(
                        get_temp_view(20), 0.8 * te, get_view(best_y), 0.2 * te,
                        spr_sites, p_scale_total, tp_vals, cand_tp
                    );
                    if (ll_82 > best_active_ll) {
                        best_active_ll = ll_82;
                        best_tp = cand_tp;
                        best_tx = 0.8 * te;
                        best_ty = 0.2 * te;
                    }
                }

                if (best_x != -1 && best_active_ll > base_active_ll + 1e-3) {
                    // Apply the improving SPR move using our 4-step virtual root walk!
                    int start_root = (best_side == 0) ? a : b;
                    int other_nb   = (best_side == 0) ? b : a;

                    // Step 1: Suppress u, connect start_root and other_nb with length t_ab, make start_root the root
                    tree.parent[other_nb] = start_root;
                    tree.parent_len[other_nb] = t_ab;
                    int sr0 = tree.children[start_root][0];
                    int sr1 = tree.children[start_root][1];
                    tree.children[start_root] = {sr0, sr1, other_nb};
                    tree.deg[start_root] = 3;
                    tree.parent[start_root] = -1;
                    tree.parent_len[start_root] = 0.0;
                    tree.root = start_root;

                    // Step 2: Walk virtual root from start_root to best_x
                    move_virtual_root_to(best_x);

                    // Step 3: Remove best_y from best_x's 3 children
                    int xo0 = -1, xo1 = -1;
                    for (int i = 0; i < 3; ++i) {
                        int c = tree.children[best_x][i];
                        if (c != best_y) {
                            if (xo0 == -1) xo0 = c;
                            else xo1 = c;
                        }
                    }
                    tree.children[best_x] = {xo0, xo1, -1};
                    tree.deg[best_x] = 2;
                    tree.parent[best_x] = u;
                    tree.parent_len[best_x] = best_tx;
                    update_node_clv(best_x);

                    // Step 4: Re-insert u with p between best_x and best_y, make u = tree.root
                    tree.parent[best_y] = u;
                    tree.parent_len[best_y] = best_ty;
                    tree.parent[p] = u;
                    tree.parent_len[p] = best_tp;
                    tree.children[u] = {best_x, best_y, p};
                    tree.deg[u] = 3;
                    tree.parent[u] = -1;
                    tree.parent_len[u] = 0.0;
                    tree.root = u;

                    // Optimize the 3 local branches around u
                    compute_combined_clv(
                        get_view(best_y), tree.parent_len[best_y],
                        get_view(p), tree.parent_len[p],
                        temp_clvs[0].clv.data(), temp_clvs[0].scale.data(), temp_clvs[0].gap.data()
                    );
                    tree.parent_len[best_x] = optimize_edge(get_view(best_x), get_temp_view(0), tree.parent_len[best_x], 3);

                    compute_combined_clv(
                        get_view(best_x), tree.parent_len[best_x],
                        get_view(p), tree.parent_len[p],
                        temp_clvs[0].clv.data(), temp_clvs[0].scale.data(), temp_clvs[0].gap.data()
                    );
                    tree.parent_len[best_y] = optimize_edge(get_view(best_y), get_temp_view(0), tree.parent_len[best_y], 3);

                    compute_combined_clv(
                        get_view(best_x), tree.parent_len[best_x],
                        get_view(best_y), tree.parent_len[best_y],
                        temp_clvs[0].clv.data(), temp_clvs[0].scale.data(), temp_clvs[0].gap.data()
                    );
                    tree.parent_len[p] = optimize_edge(get_temp_view(0), get_view(p), tree.parent_len[p], 3, &current_ll);

                    out_spr_moves++;
                    break; // Move on to next internal node u
                }
            }
        }
        return current_ll;
    }

    // Optimize Gamma shape alpha (and for DNA, GTR 6 relative rates; for Protein, check empirical vs LG frequencies)
    void optimize_model_parameters(bool opt_rates) {
        // 1. Optimize Gamma shape parameter alpha in [0.05, 20.0] using golden-section / coordinate search
        auto eval_alpha = [&](double a) -> double {
            model.alpha = a;
            model.build_decomposition();
            update_all_clvs();
            return compute_tree_lnL();
        };

        double best_alpha = model.alpha;
        double best_ll = eval_alpha(best_alpha);

        // Coarse grid check on alpha if first time
        const double alpha_grid[] = {0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 5.0};
        for (double a : alpha_grid) {
            if (std::fabs(a - best_alpha) < 0.05) continue;
            double ll = eval_alpha(a);
            if (ll > best_ll) {
                best_ll = ll;
                best_alpha = a;
            }
        }
        // Local refinement on log(alpha)
        double step = 0.25;
        for (int iter = 0; iter < 5; ++iter) {
            double a_hi = std::clamp(best_alpha * std::exp(step), 0.05, 30.0);
            double ll_hi = eval_alpha(a_hi);
            if (ll_hi > best_ll) {
                best_ll = ll_hi;
                best_alpha = a_hi;
            } else {
                double a_lo = std::clamp(best_alpha * std::exp(-step), 0.05, 30.0);
                double ll_lo = eval_alpha(a_lo);
                if (ll_lo > best_ll) {
                    best_ll = ll_lo;
                    best_alpha = a_lo;
                }
            }
            step *= 0.5;
        }
        model.alpha = best_alpha;
        model.build_decomposition();

        if (!opt_rates) {
            update_all_clvs();
            return;
        }

        if (aln.is_dna) {
            // Optimize the 5 free GTR relative rates (fixing R[GT] = R[2*4+3] = 1.0)
            const std::pair<int, int> pairs[5] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}};
            model.R[2 * 4 + 3] = model.R[3 * 4 + 2] = 1.0;

            for (int round = 0; round < 2; ++round) {
                double r_step = (round == 0) ? 0.25 : 0.10;
                for (int idx = 0; idx < 5; ++idx) {
                    int i = pairs[idx].first;
                    int j = pairs[idx].second;
                    double cur_r = model.R[i * 4 + j];

                    double r_up = std::clamp(cur_r * std::exp(r_step), 0.02, 50.0);
                    model.R[i * 4 + j] = model.R[j * 4 + i] = r_up;
                    model.build_decomposition();
                    update_all_clvs();
                    double ll_up = compute_tree_lnL();

                    if (ll_up > best_ll) {
                        best_ll = ll_up;
                        continue;
                    }

                    double r_dn = std::clamp(cur_r * std::exp(-r_step), 0.02, 50.0);
                    model.R[i * 4 + j] = model.R[j * 4 + i] = r_dn;
                    model.build_decomposition();
                    update_all_clvs();
                    double ll_dn = compute_tree_lnL();

                    if (ll_dn > best_ll) {
                        best_ll = ll_dn;
                    } else {
                        model.R[i * 4 + j] = model.R[j * 4 + i] = cur_r;
                    }
                }
            }
            model.build_decomposition();
            update_all_clvs();
        } else {
            // For Protein, test if empirical frequencies (+F) or blended frequencies beat default LG frequencies
            std::vector<double> orig_pi = model.pi;
            model.pi = aln.emp_pi;
            model.build_decomposition();
            update_all_clvs();
            double ll_emp = compute_tree_lnL();
            if (ll_emp > best_ll) {
                best_ll = ll_emp;
            } else {
                model.pi = orig_pi;
                model.build_decomposition();
                update_all_clvs();
            }
        }
    }

    // Write unrooted Newick string to file (iterative to avoid recursion stack overflow on deep 10k trees)
    void write_newick(const std::string& out_path) const {
        std::ofstream out(out_path);
        if (!out) {
            throw std::runtime_error("Cannot open output Newick file: " + out_path);
        }
        out << std::fixed << std::setprecision(6);

        struct Frame {
            int u;
            int child_idx;
        };
        std::vector<Frame> stack;
        stack.push_back({tree.root, 0});

        while (!stack.empty()) {
            Frame& fr = stack.back();
            int u = fr.u;
            if (u < N) {
                out << aln.taxa_names[u] << ":" << std::max(1e-6, tree.parent_len[u]);
                stack.pop_back();
                continue;
            }
            int d = tree.deg[u];
            if (fr.child_idx == 0) {
                out << "(";
            } else if (fr.child_idx < d) {
                out << ",";
            }
            if (fr.child_idx < d) {
                int c = tree.children[u][fr.child_idx];
                fr.child_idx++;
                stack.push_back({c, 0});
            } else {
                out << ")";
                if (u != tree.root) {
                    out << ":" << std::max(1e-6, tree.parent_len[u]);
                } else {
                    out << ";\n";
                }
                stack.pop_back();
            }
        }
    }
};

} // namespace phylo
