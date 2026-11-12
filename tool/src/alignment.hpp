#pragma once
#include <string>
#include <vector>
#include <array>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <numeric>

namespace phylo {

constexpr uint8_t GAP_STATE = 255;

struct Alignment {
    bool is_dna = true;
    int S = 4;                  // 4 for DNA, 20 for Protein
    int num_tip_codes = 14;     // 0..S-1 unambiguous, S..num_tip_codes-1 ambiguous
    std::vector<uint32_t> tip_mask; // bitmask of states 0..S-1 for each tip code

    int num_taxa = 0;
    int raw_length = 0;
    int num_patterns = 0;

    std::vector<std::string> taxa_names;
    std::vector<std::string> raw_seqs;

    // Pattern-compressed data:
    // tip_states[i * num_patterns + p] is in {0..num_tip_codes-1} or GAP_STATE (255)
    std::vector<uint8_t> tip_states;
    std::vector<int32_t> pattern_weights;
    std::vector<float> pattern_weights_f;

    // Empirical state frequencies
    std::vector<double> emp_pi;
    // Initial GTR 6 rates estimate for DNA (AC, AG, AT, CG, CT, GT)
    std::array<double, 6> init_gtr_rates = {1.0, 2.5, 1.0, 1.0, 2.5, 1.0};

    void load_fasta(const std::string& path) {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("Cannot open FASTA file: " + path);
        }
        taxa_names.clear();
        raw_seqs.clear();
        std::string line;
        std::string cur_seq;
        bool in_seq = false;

        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '>') {
                if (in_seq) {
                    raw_seqs.push_back(std::move(cur_seq));
                    cur_seq.clear();
                }
                in_seq = true;
                size_t start = 1;
                while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
                size_t end = start;
                while (end < line.size() && line[end] != ' ' && line[end] != '\t') ++end;
                taxa_names.push_back(line.substr(start, end - start));
            } else if (in_seq) {
                for (char c : line) {
                    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                        cur_seq.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
                    }
                }
            }
        }
        if (in_seq) {
            raw_seqs.push_back(std::move(cur_seq));
        }
        num_taxa = static_cast<int>(taxa_names.size());
        if (num_taxa == 0) {
            throw std::runtime_error("No sequences found in FASTA file");
        }
        raw_length = static_cast<int>(raw_seqs[0].size());
        for (int i = 1; i < num_taxa; ++i) {
            if (static_cast<int>(raw_seqs[i].size()) != raw_length) {
                throw std::runtime_error("Inconsistent sequence lengths in MSA");
            }
        }

        detect_alphabet();
        encode_and_compress();
    }

    void detect_alphabet() {
        uint64_t non_gap = 0;
        uint64_t dna_chars = 0;
        uint64_t aa_only_chars = 0;
        for (const auto& s : raw_seqs) {
            for (char c : s) {
                if (c == '-' || c == '?' || c == '.' || c == '*') continue;
                non_gap++;
                if (c == 'A' || c == 'C' || c == 'G' || c == 'T' || c == 'U' || c == 'N') {
                    dna_chars++;
                } else if (c == 'E' || c == 'F' || c == 'I' || c == 'L' || c == 'P' || c == 'Q' || c == 'Z' || c == 'J') {
                    aa_only_chars++;
                }
            }
        }
        if (non_gap == 0 || (static_cast<double>(dna_chars) / non_gap >= 0.85 &&
                             static_cast<double>(aa_only_chars) / non_gap < 0.02)) {
            is_dna = true;
            S = 4;
            num_tip_codes = 14;
            tip_mask = {
                0b0001, // 0: A
                0b0010, // 1: C
                0b0100, // 2: G
                0b1000, // 3: T/U
                0b0101, // 4: R (A|G)
                0b1010, // 5: Y (C|T)
                0b0110, // 6: S (C|G)
                0b1001, // 7: W (A|T)
                0b1100, // 8: K (G|T)
                0b0011, // 9: M (A|C)
                0b1110, // 10: B (C|G|T)
                0b1101, // 11: D (A|G|T)
                0b1011, // 12: H (A|C|T)
                0b0111  // 13: V (A|C|G)
            };
        } else {
            is_dna = false;
            S = 20;
            num_tip_codes = 23;
            tip_mask.resize(23);
            for (int i = 0; i < 20; ++i) tip_mask[i] = (1u << i);
            tip_mask[20] = (1u << 2) | (1u << 3);   // B = N(2) | D(3)
            tip_mask[21] = (1u << 5) | (1u << 6);   // Z = Q(5) | E(6)
            tip_mask[22] = (1u << 9) | (1u << 10);  // J = I(9) | L(10)
        }
    }

    uint8_t encode_char(char c) const {
        if (is_dna) {
            switch (c) {
                case 'A': return 0;
                case 'C': return 1;
                case 'G': return 2;
                case 'T': case 'U': return 3;
                case 'R': return 4;
                case 'Y': return 5;
                case 'S': return 6;
                case 'W': return 7;
                case 'K': return 8;
                case 'M': return 9;
                case 'B': return 10;
                case 'D': return 11;
                case 'H': return 12;
                case 'V': return 13;
                default: return GAP_STATE;
            }
        } else {
            // Standard LG order: A, R, N, D, C, Q, E, G, H, I, L, K, M, F, P, S, T, W, Y, V
            switch (c) {
                case 'A': return 0;
                case 'R': return 1;
                case 'N': return 2;
                case 'D': return 3;
                case 'C': return 4;
                case 'Q': return 5;
                case 'E': return 6;
                case 'G': return 7;
                case 'H': return 8;
                case 'I': return 9;
                case 'L': return 10;
                case 'K': return 11;
                case 'M': return 12;
                case 'F': return 13;
                case 'P': return 14;
                case 'S': return 15;
                case 'T': return 16;
                case 'W': return 17;
                case 'Y': return 18;
                case 'V': return 19;
                case 'B': return 20;
                case 'Z': return 21;
                case 'J': return 22;
                default: return GAP_STATE;
            }
        }
    }

    void encode_and_compress() {
        // Build column vectors for pattern compression
        std::vector<int> col_order;
        col_order.reserve(raw_length);
        std::vector<uint8_t> encoded_raw(static_cast<size_t>(num_taxa) * raw_length, GAP_STATE);

        emp_pi.assign(S, 1.0); // small pseudocount
        for (int i = 0; i < num_taxa; ++i) {
            const std::string& seq = raw_seqs[i];
            uint8_t* row = &encoded_raw[static_cast<size_t>(i) * raw_length];
            for (int c = 0; c < raw_length; ++c) {
                uint8_t code = encode_char(seq[c]);
                row[c] = code;
                if (code < S) {
                    emp_pi[code] += 1.0;
                }
            }
        }
        double sum_pi = 0.0;
        for (int s = 0; s < S; ++s) sum_pi += emp_pi[s];
        for (int s = 0; s < S; ++s) emp_pi[s] /= sum_pi;

        // Keep columns that have at least one non-gap character
        for (int c = 0; c < raw_length; ++c) {
            bool any_non_gap = false;
            for (int i = 0; i < num_taxa; ++i) {
                if (encoded_raw[static_cast<size_t>(i) * raw_length + c] != GAP_STATE) {
                    any_non_gap = true;
                    break;
                }
            }
            if (any_non_gap) col_order.push_back(c);
        }
        if (col_order.empty() && raw_length > 0) {
            col_order.push_back(0);
        }

        // Compute 64-bit hashes per column to speed up sorting/deduplication
        std::vector<uint64_t> col_hash(raw_length, 0);
        for (int c : col_order) {
            uint64_t h = 1469598103934665603ULL;
            for (int i = 0; i < num_taxa; ++i) {
                h ^= encoded_raw[static_cast<size_t>(i) * raw_length + c];
                h *= 1099511628211ULL;
            }
            col_hash[c] = h;
        }

        std::sort(col_order.begin(), col_order.end(), [&](int c1, int c2) {
            if (col_hash[c1] != col_hash[c2]) return col_hash[c1] < col_hash[c2];
            for (int i = 0; i < num_taxa; ++i) {
                uint8_t v1 = encoded_raw[static_cast<size_t>(i) * raw_length + c1];
                uint8_t v2 = encoded_raw[static_cast<size_t>(i) * raw_length + c2];
                if (v1 != v2) return v1 < v2;
            }
            return false;
        });

        std::vector<int> unique_cols;
        pattern_weights.clear();
        for (size_t idx = 0; idx < col_order.size(); ++idx) {
            int c = col_order[idx];
            if (unique_cols.empty()) {
                unique_cols.push_back(c);
                pattern_weights.push_back(1);
            } else {
                int prev_c = unique_cols.back();
                bool same = (col_hash[c] == col_hash[prev_c]);
                if (same) {
                    for (int i = 0; i < num_taxa; ++i) {
                        if (encoded_raw[static_cast<size_t>(i) * raw_length + c] !=
                            encoded_raw[static_cast<size_t>(i) * raw_length + prev_c]) {
                            same = false;
                            break;
                        }
                    }
                }
                if (same) {
                    pattern_weights.back() += 1;
                } else {
                    unique_cols.push_back(c);
                    pattern_weights.push_back(1);
                }
            }
        }

        num_patterns = static_cast<int>(unique_cols.size());
        pattern_weights_f.resize(num_patterns);
        for (int p = 0; p < num_patterns; ++p) {
            pattern_weights_f[p] = static_cast<float>(pattern_weights[p]);
        }

        tip_states.resize(static_cast<size_t>(num_taxa) * num_patterns);
        for (int i = 0; i < num_taxa; ++i) {
            const uint8_t* raw_row = &encoded_raw[static_cast<size_t>(i) * raw_length];
            uint8_t* pat_row = &tip_states[static_cast<size_t>(i) * num_patterns];
            for (int p = 0; p < num_patterns; ++p) {
                pat_row[p] = raw_row[unique_cols[p]];
            }
        }

        // Free raw_seqs to save memory
        raw_seqs.clear();
        raw_seqs.shrink_to_fit();
    }
};

} // namespace phylo
