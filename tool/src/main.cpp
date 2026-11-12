#include "alignment.hpp"
#include "models.hpp"
#include "distance_nj.hpp"
#include "tree_ml.hpp"
#include <iostream>
#include <chrono>
#include <omp.h>

using namespace phylo;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <msa.fasta> <out.nwk> [threads]\n";
        return 1;
    }
    std::string msa_path = argv[1];
    std::string out_path = argv[2];
    int threads = (argc >= 4) ? std::max(1, std::atoi(argv[3])) : 8;
    omp_set_num_threads(threads);

    auto t_start = std::chrono::steady_clock::now();
    auto elapsed_sec = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    Alignment aln;
    aln.load_fasta(msa_path);
    const int N = aln.num_taxa;

    // Handle trivial N <= 3 cases
    if (N == 1) {
        std::ofstream out(out_path);
        out << "(" << aln.taxa_names[0] << ":0.001);\n";
        return 0;
    }
    if (N == 2) {
        std::ofstream out(out_path);
        out << "(" << aln.taxa_names[0] << ":0.05," << aln.taxa_names[1] << ":0.05);\n";
        return 0;
    }
    if (N == 3) {
        std::ofstream out(out_path);
        out << "(" << aln.taxa_names[0] << ":0.05," << aln.taxa_names[1] << ":0.05," << aln.taxa_names[2] << ":0.05);\n";
        return 0;
    }

    SubstitutionModel model;
    if (aln.is_dna) {
        std::array<double, 4> pi4 = {aln.emp_pi[0], aln.emp_pi[1], aln.emp_pi[2], aln.emp_pi[3]};
        model = make_gtr_model(aln.init_gtr_rates, pi4, 0.8);
    } else {
        model = make_lg_model(0.8);
    }

    // Stage 1: Initial ML/Gamma pairwise distances and MVR-BIONJ starting tree
    std::vector<float> D_mat, V_mat;
    compute_pairwise_distances(aln, model, D_mat, V_mat);
    TreeTopology init_tree = build_bionj_tree(N, D_mat, V_mat);

    // Free distance matrices if N is large to conserve memory during CLV allocation
    D_mat.clear(); D_mat.shrink_to_fit();
    V_mat.clear(); V_mat.shrink_to_fit();

    TreeML engine(aln, model, init_tree);
    engine.update_all_clvs();
    engine.write_newick(out_path);

    int nni_swaps = 0;
    double cur_ll = engine.sweep_branches_and_nni(true, 2, nni_swaps);
    engine.write_newick(out_path);

    // Optimize substitution model parameters (alpha + GTR rates / LG frequencies)
    engine.optimize_model_parameters(true);
    cur_ll = engine.sweep_branches_and_nni(true, 3, nni_swaps);
    engine.write_newick(out_path);

    // Stage 2: Recompute pairwise ML distances under the fitted model parameters if N <= 2500
    if (N <= 2500) {
        std::vector<float> D2, V2;
        compute_pairwise_distances(aln, engine.model, D2, V2);
        TreeTopology tree2 = build_bionj_tree(N, D2, V2);
        D2.clear(); D2.shrink_to_fit();
        V2.clear(); V2.shrink_to_fit();

        TreeTopology saved_tree = engine.tree;
        double saved_ll = cur_ll;

        engine.tree = tree2;
        engine.update_all_clvs();
        int swaps2 = 0;
        double ll2 = engine.sweep_branches_and_nni(true, 3, swaps2);
        if (ll2 > saved_ll) {
            cur_ll = ll2;
            engine.write_newick(out_path);
        } else {
            engine.tree = saved_tree;
            engine.update_all_clvs();
            cur_ll = saved_ll;
        }
    }

    // Iterative NNI + SPR search schedule adapted to N and pattern workload P * S
    const long long ps_work = static_cast<long long>(aln.num_patterns) * aln.S;
    int max_rounds = (N <= 200) ? 10 : ((N <= 2000) ? 6 : 4);
    int spr_radius = 6;
    if (N <= 200) {
        spr_radius = 8;
    } else if (N <= 2000) {
        spr_radius = (ps_work <= 250000) ? 6 : 4;
    } else {
        spr_radius = (ps_work <= 25000) ? 4 : 3;
    }
    const double time_budget = (N <= 2500) ? 4500.0 : 28000.0;

    for (int round = 0; round < max_rounds; ++round) {
        if (elapsed_sec() > time_budget) break;

        int swaps = 0;
        cur_ll = engine.sweep_branches_and_nni(true, 3, swaps);
        engine.write_newick(out_path);

        if (elapsed_sec() > time_budget) break;

        int spr_moves = 0;
        if (N <= 3000 || round <= 1) {
            int cur_rad = (N > 3000 && round == 1) ? 3 : spr_radius;
            cur_ll = engine.sweep_spr(cur_rad, spr_moves);
            engine.write_newick(out_path);
        }

        if (round == 1 && elapsed_sec() < 0.5 * time_budget) {
            engine.optimize_model_parameters(true);
        }

        if (swaps == 0 && spr_moves == 0) {
            break;
        }
    }

    // Final branch length polish
    int dummy_swaps = 0;
    cur_ll = engine.sweep_branches_and_nni(false, 4, dummy_swaps);
    engine.write_newick(out_path);

    return 0;
}
