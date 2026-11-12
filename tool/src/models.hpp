#pragma once
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <cstring>

namespace phylo {

// Regularized lower incomplete gamma P(a, x) = gamma(a, x) / Gamma(a)
inline double gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (x < a + 1.0) {
        // Series representation
        double ap = a;
        double del = 1.0 / a;
        double sum = del;
        for (int n = 1; n <= 200; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        double log_pref = -x + a * std::log(x) - std::lgamma(a);
        if (log_pref < -700.0) return 0.0;
        return std::min(1.0, sum * std::exp(log_pref));
    } else {
        // Continued fraction representation for Q(a, x) = 1 - P(a, x)
        const double FPMIN = 1e-300;
        double b = x + 1.0 - a;
        double c = 1.0 / FPMIN;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 200; ++i) {
            double an = -i * (i - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < FPMIN) d = FPMIN;
            c = b + an / c;
            if (std::fabs(c) < FPMIN) c = FPMIN;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < 1e-14) break;
        }
        double log_pref = -x + a * std::log(x) - std::lgamma(a);
        if (log_pref < -700.0) return 1.0;
        double q = h * std::exp(log_pref);
        return std::max(0.0, 1.0 - q);
    }
}

// Inverse of P(a, x) = p with respect to x
inline double gamma_p_inv(double a, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return a * 100.0;

    double lga = std::lgamma(a);
    double x = a;
    if (a > 1.0) {
        // Normal quantile approximation for Wilson-Hilferty
        // Approximate inverse normal for p in {0.25, 0.5, 0.75} or general p
        double t = std::sqrt(-2.0 * std::log(std::min(p, 1.0 - p)));
        double z = t - (2.30753 + 0.27061 * t) / (1.0 + t * (0.99229 + 0.04481 * t));
        if (p < 0.5) z = -z;
        double w = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * std::sqrt(a));
        x = a * w * w * w;
        if (x <= 0.0) x = 0.5 * a;
    } else {
        double c = std::log(p * a) + lga;
        x = std::exp(c / a);
        if (x <= 0.0) x = 1e-12;
    }

    // Safeguarded Halley/Newton iteration
    double lo = 0.0;
    double hi = std::max(a * 50.0, x * 10.0 + 20.0);
    while (gamma_p(a, hi) < p && hi < 1e6) hi *= 2.0;

    for (int iter = 0; iter < 40; ++iter) {
        double err = gamma_p(a, x) - p;
        if (err < 0.0) lo = x;
        else hi = x;
        if (std::fabs(err) < 1e-13) break;

        double log_pdf = (a - 1.0) * std::log(x) - x - lga;
        double pdf = (log_pdf > -700.0) ? std::exp(log_pdf) : 0.0;
        if (pdf <= 1e-300) {
            x = 0.5 * (lo + hi);
            continue;
        }
        double step = err / pdf;
        // Halley correction: f''/f' = (a - 1)/x - 1
        double dlog_pdf = (a - 1.0) / x - 1.0;
        double denom = 1.0 - 0.5 * step * dlog_pdf;
        double dx = (std::fabs(denom) > 0.2) ? (step / denom) : step;
        double x_new = x - dx;
        if (x_new <= lo || x_new >= hi) {
            x_new = 0.5 * (lo + hi);
        }
        if (std::fabs(x_new - x) < 1e-13 * x) {
            x = x_new;
            break;
        }
        x = x_new;
    }
    return x;
}

// Compute 4 discrete Gamma category mean rates (Yang 1994)
inline std::array<double, 4> compute_gamma_rates(double alpha) {
    alpha = std::clamp(alpha, 0.02, 100.0);
    std::array<double, 5> cuts;
    cuts[0] = 0.0;
    for (int k = 1; k < 4; ++k) {
        double xk = gamma_p_inv(alpha, 0.25 * k);
        cuts[k] = gamma_p(alpha + 1.0, xk);
    }
    cuts[4] = 1.0;
    std::array<double, 4> rates;
    double sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        rates[k] = std::max(1e-8, 4.0 * (cuts[k + 1] - cuts[k]));
        sum += rates[k];
    }
    double norm = 4.0 / sum;
    for (int k = 0; k < 4; ++k) rates[k] *= norm;
    return rates;
}

// Cyclic Jacobi eigenvalue algorithm for real symmetric S x S matrix B
inline void jacobi_eigen(int S, const std::vector<double>& B_in,
                         std::vector<double>& evals, std::vector<double>& U) {
    std::vector<double> A = B_in;
    U.assign(S * S, 0.0);
    for (int i = 0; i < S; ++i) U[i * S + i] = 1.0;

    for (int sweep = 0; sweep < 80; ++sweep) {
        double off_norm = 0.0;
        for (int p = 0; p < S; ++p) {
            for (int q = p + 1; q < S; ++q) {
                off_norm += A[p * S + q] * A[p * S + q];
            }
        }
        if (off_norm < 1e-28) break;

        for (int p = 0; p < S - 1; ++p) {
            for (int q = p + 1; q < S; ++q) {
                double apq = A[p * S + q];
                if (std::fabs(apq) < 1e-16) continue;
                double app = A[p * S + p];
                double aqq = A[q * S + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                A[p * S + p] = app - t * apq;
                A[q * S + q] = aqq + t * apq;
                A[p * S + q] = A[q * S + p] = 0.0;

                for (int r = 0; r < S; ++r) {
                    if (r != p && r != q) {
                        double arp = A[r * S + p];
                        double arq = A[r * S + q];
                        A[r * S + p] = A[p * S + r] = c * arp - s * arq;
                        A[r * S + q] = A[q * S + r] = s * arp + c * arq;
                    }
                }
                for (int r = 0; r < S; ++r) {
                    double urp = U[r * S + p];
                    double urq = U[r * S + q];
                    U[r * S + p] = c * urp - s * urq;
                    U[r * S + q] = s * urp + c * urq;
                }
            }
        }
    }

    evals.resize(S);
    for (int i = 0; i < S; ++i) evals[i] = A[i * S + i];

    // Sort eigenvalues descending so evals[0] == 0 is the stationary eigenvalue
    std::vector<int> order(S);
    for (int i = 0; i < S; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return evals[a] > evals[b];
    });
    std::vector<double> sorted_evals(S);
    std::vector<double> sorted_U(S * S);
    for (int m = 0; m < S; ++m) {
        int col = order[m];
        sorted_evals[m] = evals[col];
        for (int r = 0; r < S; ++r) {
            sorted_U[r * S + m] = U[r * S + col];
        }
    }
    sorted_evals[0] = 0.0; // exact stationary eigenvalue
    for (int m = 1; m < S; ++m) {
        if (sorted_evals[m] > -1e-12) sorted_evals[m] = -1e-12;
    }
    evals.swap(sorted_evals);
    U.swap(sorted_U);
}

struct SubstitutionModel {
    int S = 4; // 4 for DNA, 20 for Protein
    double alpha = 1.0;
    std::array<double, 4> gamma_rates = {1.0, 1.0, 1.0, 1.0};
    std::vector<double> pi;      // length S
    std::vector<double> R;       // S x S symmetric exchangeabilities
    std::vector<double> Q;       // S x S normalized rate matrix
    std::vector<double> evals;   // length S
    std::vector<double> V;       // S x S right eigenvectors of Q
    std::vector<double> Vinv;    // S x S left eigenvectors of Q
    std::vector<float> V_f;      // float version of V
    std::vector<float> Vinv_f;   // float version of Vinv
    std::vector<float> pi_f;     // float version of pi

    void build_decomposition() {
        gamma_rates = compute_gamma_rates(alpha);
        double sum_pi = 0.0;
        for (int i = 0; i < S; ++i) {
            pi[i] = std::max(pi[i], 1e-6);
            sum_pi += pi[i];
        }
        for (int i = 0; i < S; ++i) pi[i] /= sum_pi;

        Q.assign(S * S, 0.0);
        double mu = 0.0;
        for (int i = 0; i < S; ++i) {
            double row_sum = 0.0;
            for (int j = 0; j < S; ++j) {
                if (i != j) {
                    double qij = R[i * S + j] * pi[j];
                    Q[i * S + j] = qij;
                    row_sum += qij;
                }
            }
            Q[i * S + i] = -row_sum;
            mu += pi[i] * row_sum;
        }
        double inv_mu = (mu > 0.0) ? (1.0 / mu) : 1.0;
        for (double& q : Q) q *= inv_mu;

        // Symmetric matrix B_ij = sqrt(pi_i) * Q_ij / sqrt(pi_j)
        std::vector<double> sqrt_pi(S), inv_sqrt_pi(S);
        for (int i = 0; i < S; ++i) {
            sqrt_pi[i] = std::sqrt(pi[i]);
            inv_sqrt_pi[i] = 1.0 / sqrt_pi[i];
        }
        std::vector<double> B(S * S, 0.0);
        for (int i = 0; i < S; ++i) {
            B[i * S + i] = Q[i * S + i];
            for (int j = i + 1; j < S; ++j) {
                double bij = R[i * S + j] * inv_mu * sqrt_pi[i] * sqrt_pi[j];
                B[i * S + j] = B[j * S + i] = bij;
            }
        }
        std::vector<double> U;
        jacobi_eigen(S, B, evals, U);

        V.resize(S * S);
        Vinv.resize(S * S);
        V_f.resize(S * S);
        Vinv_f.resize(S * S);
        pi_f.resize(S);
        for (int i = 0; i < S; ++i) {
            pi_f[i] = static_cast<float>(pi[i]);
            for (int m = 0; m < S; ++m) {
                V[i * S + m] = inv_sqrt_pi[i] * U[i * S + m];
                Vinv[m * S + i] = U[i * S + m] * sqrt_pi[i];
                V_f[i * S + m] = static_cast<float>(V[i * S + m]);
                Vinv_f[m * S + i] = static_cast<float>(Vinv[m * S + i]);
            }
        }
    }

    // Compute transition matrix P^(k)(t) for all 4 gamma categories: out_P has size 4 * S * S
    void compute_P(double t, float* out_P) const {
        t = std::clamp(t, 1e-7, 20.0);
        double exp_lam[20];
        for (int k = 0; k < 4; ++k) {
            double rt = gamma_rates[k] * t;
            for (int m = 0; m < S; ++m) {
                exp_lam[m] = std::exp(evals[m] * rt);
            }
            float* Pk = out_P + k * S * S;
            for (int i = 0; i < S; ++i) {
                const double* Vi = &V[i * S];
                for (int j = 0; j < S; ++j) {
                    double s = 0.0;
                    for (int m = 0; m < S; ++m) {
                        s += Vi[m] * exp_lam[m] * Vinv[m * S + j];
                    }
                    Pk[i * S + j] = static_cast<float>(std::max(1e-30, s));
                }
            }
        }
    }

    // Compute P, dP/dt, d2P/dt2 for all 4 gamma categories
    void compute_P_derivs(double t, float* out_P, float* out_d1, float* out_d2) const {
        t = std::clamp(t, 1e-7, 20.0);
        double e0[20], e1[20], e2[20];
        for (int k = 0; k < 4; ++k) {
            double r = gamma_rates[k];
            double rt = r * t;
            for (int m = 0; m < S; ++m) {
                double lr = evals[m] * r;
                e0[m] = std::exp(evals[m] * rt);
                e1[m] = lr * e0[m];
                e2[m] = lr * e1[m];
            }
            float* Pk = out_P + k * S * S;
            float* d1k = out_d1 + k * S * S;
            float* d2k = out_d2 + k * S * S;
            for (int i = 0; i < S; ++i) {
                const double* Vi = &V[i * S];
                for (int j = 0; j < S; ++j) {
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                    for (int m = 0; m < S; ++m) {
                        double v_vi = Vi[m] * Vinv[m * S + j];
                        s0 += v_vi * e0[m];
                        s1 += v_vi * e1[m];
                        s2 += v_vi * e2[m];
                    }
                    Pk[i * S + j] = static_cast<float>(std::max(1e-30, s0));
                    d1k[i * S + j] = static_cast<float>(s1);
                    d2k[i * S + j] = static_cast<float>(s2);
                }
            }
        }
    }
};

// Initialize a GTR+G4 nucleotide model (S = 4: A=0, C=1, G=2, T=3)
// rate_params = {AC, AG, AT, CG, CT, GT}
inline SubstitutionModel make_gtr_model(const std::array<double, 6>& rates6,
                                        const std::array<double, 4>& freqs,
                                        double alpha) {
    SubstitutionModel m;
    m.S = 4;
    m.alpha = alpha;
    m.pi.assign(freqs.begin(), freqs.end());
    m.R.assign(16, 0.0);
    int idx = 0;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            double r = std::clamp(rates6[idx++], 0.01, 100.0);
            m.R[i * 4 + j] = m.R[j * 4 + i] = r;
        }
    }
    m.build_decomposition();
    return m;
}

// Initialize an LG+G4 protein model (S = 20: A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V)
inline SubstitutionModel make_lg_model(double alpha, const std::vector<double>* custom_pi = nullptr) {
    // Official Le & Gascuel (2008) lower-triangular 190 exchangeabilities
    static const double LG_LOWER[190] = {
        0.425093,
        0.276818, 0.751878,
        0.395144, 0.123954, 5.076149,
        2.489084, 0.534551, 0.528768, 0.062556,
        0.969894, 2.807908, 1.695752, 0.523386, 0.084808,
        1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591,
        2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847,
        0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484,
        0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882,
        0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067,
        0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500,
        1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604,
        0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853,
        1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464,
        4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
        2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
        0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825,
        0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815,
        2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313
    };
    static const double LG_PI[20] = {
        0.07906592, 0.05594094, 0.04197696, 0.05305195, 0.01293699,
        0.04076696, 0.07158593, 0.05733694, 0.02235498, 0.06215694,
        0.09908090, 0.06459994, 0.02295098, 0.04230196, 0.04403996,
        0.06119694, 0.05328695, 0.01206599, 0.03415497, 0.06914693
    };

    SubstitutionModel m;
    m.S = 20;
    m.alpha = alpha;
    if (custom_pi && static_cast<int>(custom_pi->size()) == 20) {
        m.pi = *custom_pi;
    } else {
        m.pi.assign(LG_PI, LG_PI + 20);
    }
    m.R.assign(400, 0.0);
    int idx = 0;
    for (int i = 1; i < 20; ++i) {
        for (int j = 0; j < i; ++j) {
            double r = LG_LOWER[idx++];
            m.R[i * 20 + j] = m.R[j * 20 + i] = r;
        }
    }
    m.build_decomposition();
    return m;
}

} // namespace phylo
