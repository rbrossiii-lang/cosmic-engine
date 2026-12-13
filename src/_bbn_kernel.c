/*
 * Cosmic Engine Frontier Lab — Phase 7: Ab-Initio C99 Big Bang Nucleosynthesis Engine
 * ===================================================================================
 * High-precision, zero-external-dependency C99 solver for:
 *   Stage 1: Non-instantaneous neutrino decoupling (T_gamma, T_nue, T_numu, ln a, t)
 *            with Fermi-Dirac massive e+/- plasma, finite-T QED pressure (NUDEC_BSM),
 *            collision integrals, and dynamic N_eff / alpha_EM / m_e / G_N scaling.
 *   Stage 2: Ab-initio weak n <-> p rates (Born + Fermi-Coulomb |Gamma|^2 + Sirlin &
 *            Czarnecki-Marciano-Sirlin radiative corrections + Seckel finite nucleon mass
 *            & weak magnetism + Brown & Sawyer thermal radiative tables), supporting both
 *            tau_n normalization and fundamental (G_F, V_ud, g_A, Q, m_e) normalization,
 *            plus electron-neutrino degeneracy xi_nu and non-unitary/weak scaling.
 *   Stage 3: L-stable 2nd-order TR-BDF2 stiff implicit solver with exact analytical
 *            12x12 Jacobian & LU Gaussian elimination for both 12-reaction and 62-reaction
 *            nuclear networks (PRIMAT & NACRE-II compilations, MC rate scaling,
 *            and self-consistent detailed balance for arbitrary nuclear masses / Q / B_D).
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <complex.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define N_SPEC 12
#define MAX_RXN 64
#define MAX_RTAB 600
#define N_WEAK_GRID 80
#define N_THERMO_OUT 256

/* 16/32/64-point Gauss-Legendre nodes/weights computed once via Newton-Raphson */
static int g_gl_init = 0;
static double g_gl64_x[64], g_gl64_w[64];
static double g_gl32_x[32], g_gl32_w[32];
static double g_gl16_x[16], g_gl16_w[16];

static void init_gl_quad(void) {
    if (g_gl_init) return;
    int sizes[3] = {16, 32, 64};
    double *xs[3] = {g_gl16_x, g_gl32_x, g_gl64_x};
    double *ws[3] = {g_gl16_w, g_gl32_w, g_gl64_w};
    for (int s = 0; s < 3; ++s) {
        int n = sizes[s];
        int m = (n + 1) / 2;
        for (int i = 0; i < m; ++i) {
            double z = cos(M_PI * (i + 0.75) / (n + 0.5));
            double pp = 0.0;
            for (int it = 0; it < 20; ++it) {
                double p1 = 1.0, p2 = 0.0;
                for (int j = 1; j <= n; ++j) {
                    double p3 = p2;
                    p2 = p1;
                    p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
                }
                pp = n * (z * p1 - p2) / (z * z - 1.0);
                double z1 = z;
                z = z1 - p1 / pp;
                if (fabs(z - z1) < 1e-15) break;
            }
            double w = 2.0 / ((1.0 - z * z) * pp * pp);
            xs[s][i] = 0.5 * (1.0 - z);
            xs[s][n - 1 - i] = 0.5 * (1.0 + z);
            ws[s][i] = 0.5 * w;
            ws[s][n - 1 - i] = 0.5 * w;
        }
    }
    g_gl_init = 1;
}

/* Global loaded physics tables */
typedef struct {
    int loaded;

    /* QED tables (ascending in T_MeV) */
    int n_qed;
    double *qed_T;
    double *qed_P2, *qed_P3;
    double *qed_dP2, *qed_dP3;
    double *qed_d2P2, *qed_d2P3;

    /* Collision suppression tables (ascending in T_MeV) */
    int n_coll;
    double *coll_T;
    double *coll_nue_ann, *coll_nue_scat;
    double *coll_numu_ann, *coll_numu_scat;

    /* Weak thermal radiative tables (ascending in T_K) */
    int n_wth;
    double *wth_TK, *wth_np, *wth_pn;

    /* Nuclear compilations: comp 0 = PRIMAT, comp 1 = NACRE-II */
    int n_rxn;
    int rxn_nT[MAX_RXN];
    double rxn_logT9[MAX_RXN][MAX_RTAB];
    double rxn_log_mu[2][MAX_RXN][MAX_RTAB];
    double rxn_log_sig[2][MAX_RXN][MAX_RTAB];

    double rxn_alpha[MAX_RXN];
    double rxn_beta[MAX_RXN];
    double rxn_gamma[MAX_RXN];
    int rxn_nin[MAX_RXN];
    int rxn_nout[MAX_RXN];
    int rxn_in[MAX_RXN][4];
    int rxn_out[MAX_RXN][4];
    int rxn_mult_in[MAX_RXN][N_SPEC];
    int rxn_mult_out[MAX_RXN][N_SPEC];
    double rxn_sym_in[MAX_RXN];
    double rxn_sym_out[MAX_RXN];
    int rxn_is_key12[MAX_RXN];
    int rxn_in_mt[MAX_RXN];
    int rxn_in_lt[MAX_RXN];

    /* Baseline constants (PDG / PRyMordial) */
    double clight, hbar, kB_MeV_K, MeV_to_K, MeV4_to_gcmm3;
    double alphaem0, GF0, Vud0, tau_n0, gA0, deltakappa0, radproton0;
    double me0, mn0, mp0, ma_MeV, mB_MeV, m_H1_u, m_He4_u;
    double GN0, T0CMB_K, n0CMB_MeV3, rhocOverh2;
    double sW20, geL, geR, gmuL, gmuR;
    double sp_dm_keV[N_SPEC];
    int sp_A[N_SPEC], sp_Z[N_SPEC];
    double sp_spin[N_SPEC];
} BBNData;

static BBNData g_db = {0};

int bbn_load_qed(int n, const double *T, const double *P2, const double *P3,
                 const double *dP2, const double *dP3, const double *d2P2, const double *d2P3) {
    init_gl_quad();
    free(g_db.qed_T); free(g_db.qed_P2); free(g_db.qed_P3);
    free(g_db.qed_dP2); free(g_db.qed_dP3); free(g_db.qed_d2P2); free(g_db.qed_d2P3);
    g_db.n_qed = n;
    size_t sz = (size_t)n * sizeof(double);
    g_db.qed_T = malloc(sz); g_db.qed_P2 = malloc(sz); g_db.qed_P3 = malloc(sz);
    g_db.qed_dP2 = malloc(sz); g_db.qed_dP3 = malloc(sz);
    g_db.qed_d2P2 = malloc(sz); g_db.qed_d2P3 = malloc(sz);
    memcpy(g_db.qed_T, T, sz); memcpy(g_db.qed_P2, P2, sz); memcpy(g_db.qed_P3, P3, sz);
    memcpy(g_db.qed_dP2, dP2, sz); memcpy(g_db.qed_dP3, dP3, sz);
    memcpy(g_db.qed_d2P2, d2P2, sz); memcpy(g_db.qed_d2P3, d2P3, sz);
    return 0;
}

int bbn_load_coll(int n, const double *T, const double *ea, const double *es,
                  const double *ma, const double *ms) {
    free(g_db.coll_T); free(g_db.coll_nue_ann); free(g_db.coll_nue_scat);
    free(g_db.coll_numu_ann); free(g_db.coll_numu_scat);
    g_db.n_coll = n;
    size_t sz = (size_t)n * sizeof(double);
    g_db.coll_T = malloc(sz);
    g_db.coll_nue_ann = malloc(sz); g_db.coll_nue_scat = malloc(sz);
    g_db.coll_numu_ann = malloc(sz); g_db.coll_numu_scat = malloc(sz);
    memcpy(g_db.coll_T, T, sz);
    memcpy(g_db.coll_nue_ann, ea, sz); memcpy(g_db.coll_nue_scat, es, sz);
    memcpy(g_db.coll_numu_ann, ma, sz); memcpy(g_db.coll_numu_scat, ms, sz);
    return 0;
}

int bbn_load_weak_th(int n, const double *TK, const double *np, const double *pn) {
    free(g_db.wth_TK); free(g_db.wth_np); free(g_db.wth_pn);
    g_db.n_wth = n;
    size_t sz = (size_t)n * sizeof(double);
    g_db.wth_TK = malloc(sz); g_db.wth_np = malloc(sz); g_db.wth_pn = malloc(sz);
    memcpy(g_db.wth_TK, TK, sz); memcpy(g_db.wth_np, np, sz); memcpy(g_db.wth_pn, pn, sz);
    return 0;
}

int bbn_load_constants(const double *c, const int *spA, const int *spZ,
                       const double *spSpin, const double *spDmKeV) {
    /* c packed array length 24 */
    g_db.clight        = c[0];
    g_db.hbar          = c[1];
    g_db.kB_MeV_K      = c[2];
    g_db.MeV_to_K      = c[3];
    g_db.MeV4_to_gcmm3 = c[4];
    g_db.alphaem0      = c[5];
    g_db.GF0           = c[6];
    g_db.Vud0          = c[7];
    g_db.tau_n0        = c[8];
    g_db.gA0           = c[9];
    g_db.deltakappa0   = c[10];
    g_db.radproton0    = c[11];
    g_db.me0           = c[12];
    g_db.mn0           = c[13];
    g_db.mp0           = c[14];
    g_db.ma_MeV        = c[15];
    g_db.mB_MeV        = c[16];
    g_db.m_H1_u        = c[17];
    g_db.m_He4_u       = c[18];
    g_db.GN0           = c[19];
    g_db.T0CMB_K       = c[20];
    g_db.n0CMB_MeV3    = c[21];
    g_db.rhocOverh2    = c[22];
    g_db.sW20          = c[23];
    /* Use PRyMordial / NUDEC effective low-energy Z couplings consistent with table */
    g_db.geL  = 0.5 + g_db.sW20;
    g_db.geR  = g_db.sW20;
    g_db.gmuL = -0.5 + g_db.sW20;
    g_db.gmuR = g_db.sW20;
    for (int s = 0; s < N_SPEC; ++s) {
        g_db.sp_A[s] = spA[s];
        g_db.sp_Z[s] = spZ[s];
        g_db.sp_spin[s] = spSpin[s];
        g_db.sp_dm_keV[s] = spDmKeV[s];
    }
    g_db.loaded = 1;
    return 0;
}

static double fact_int(int k) {
    double r = 1.0;
    for (int i = 2; i <= k; ++i) r *= i;
    return r;
}

int bbn_reset_reactions(int n_rxn) {
    g_db.n_rxn = n_rxn;
    return 0;
}

int bbn_load_reaction(int r, int nT, const double *T9,
                      const double *mu0, const double *sig0,
                      const double *mu1, const double *sig1,
                      double alpha, double beta, double gamma_val,
                      int nin, const int *in_st, int nout, const int *out_st,
                      int is_key12, int in_mt, int in_lt) {
    if (r < 0 || r >= MAX_RXN || nT > MAX_RTAB) return -1;
    g_db.rxn_nT[r] = nT;
    for (int k = 0; k < nT; ++k) {
        g_db.rxn_logT9[r][k] = log(T9[k]);
        g_db.rxn_log_mu[0][r][k]  = log(fmax(mu0[k], 1e-300));
        g_db.rxn_log_sig[0][r][k] = log(fmax(sig0[k], 1.0));
        g_db.rxn_log_mu[1][r][k]  = log(fmax(mu1[k], 1e-300));
        g_db.rxn_log_sig[1][r][k] = log(fmax(sig1[k], 1.0));
    }
    g_db.rxn_alpha[r] = alpha;
    g_db.rxn_beta[r] = beta;
    g_db.rxn_gamma[r] = gamma_val;
    g_db.rxn_nin[r] = nin;
    g_db.rxn_nout[r] = nout;
    memset(g_db.rxn_mult_in[r], 0, sizeof(g_db.rxn_mult_in[r]));
    memset(g_db.rxn_mult_out[r], 0, sizeof(g_db.rxn_mult_out[r]));
    for (int i = 0; i < nin; ++i) {
        g_db.rxn_in[r][i] = in_st[i];
        g_db.rxn_mult_in[r][in_st[i]]++;
    }
    for (int i = 0; i < nout; ++i) {
        g_db.rxn_out[r][i] = out_st[i];
        g_db.rxn_mult_out[r][out_st[i]]++;
    }
    double sf = 1.0, sb = 1.0;
    for (int s = 0; s < N_SPEC; ++s) {
        sf *= fact_int(g_db.rxn_mult_in[r][s]);
        sb *= fact_int(g_db.rxn_mult_out[r][s]);
    }
    g_db.rxn_sym_in[r] = 1.0 / sf;
    g_db.rxn_sym_out[r] = 1.0 / sb;
    g_db.rxn_is_key12[r] = is_key12;
    g_db.rxn_in_mt[r] = in_mt;
    g_db.rxn_in_lt[r] = in_lt;
    return 0;
}

/* Fast binary-search linear interpolation on ascending arrays */
static double interp1d_asc(double x, int n, const double *xs, const double *ys, int clamp) {
    if (x <= xs[0]) {
        if (clamp) return ys[0];
        double s = (ys[1] - ys[0]) / (xs[1] - xs[0]);
        return ys[0] + s * (x - xs[0]);
    }
    if (x >= xs[n - 1]) {
        if (clamp) return ys[n - 1];
        double s = (ys[n - 1] - ys[n - 2]) / (xs[n - 1] - xs[n - 2]);
        return ys[n - 1] + s * (x - xs[n - 1]);
    }
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (xs[mid] <= x) lo = mid; else hi = mid;
    }
    double t = (x - xs[lo]) / (xs[lo + 1] - xs[lo]);
    return ys[lo] + t * (ys[lo + 1] - ys[lo]);
}

/* =========================== STAGE 1: THERMODYNAMICS =========================== */

/* Exact EM energy density, pressure, and d(rho)/dT via 32-pt Gauss-Legendre in Fermi-Dirac */
static void em_thermo(double Tg, double me, double alphaem, int qed_on,
                      double *rho_out, double *p_out, double *drhodT_out) {
    double T2 = Tg * Tg, T4 = T2 * T2;
    double rho_gam = (M_PI * M_PI / 15.0) * T4;
    double p_gam = rho_gam / 3.0;
    double drho_gam = 4.0 * (M_PI * M_PI / 15.0) * T2 * Tg;

    double rho_e = 0.0, p_e = 0.0, drho_e = 0.0;
    if (Tg > 0.0) {
        double invT = 1.0 / Tg;
        double m_T = me * invT;
        if (m_T < 36.0) {
            double pref = 4.0 / (2.0 * M_PI * M_PI); /* g_e = 4 (e- and e+) */
            double pref_p = 4.0 / (6.0 * M_PI * M_PI);
            double umax = fmax(24.0, 20.0 + 0.5 * m_T);
            double s_r = 0.0, s_p = 0.0, s_d = 0.0;
            for (int i = 0; i < 32; ++i) {
                double u = umax * g_gl32_x[i];
                double w = umax * g_gl32_w[i];
                double e = sqrt(u * u + m_T * m_T);
                if (e < 80.0) {
                    double ex = exp(e);
                    double fd = 1.0 / (ex + 1.0);
                    double u2 = u * u;
                    s_r += w * u2 * e * fd;
                    s_p += w * (u2 * u2 / e) * fd;
                    s_d += w * u2 * e * e * (ex * fd * fd);
                }
            }
            rho_e = pref * T4 * s_r;
            p_e = pref_p * T4 * s_p;
            drho_e = pref * T2 * Tg * s_d;
        }
    }

    double rho_q = 0.0, p_q = 0.0, drho_q = 0.0;
    if (qed_on && Tg > 0.0) {
        double mratio = me / g_db.me0;
        double Teff = Tg / mratio;
        if (Teff > g_db.qed_T[0]) {
            double Teff_c = fmin(Teff, g_db.qed_T[g_db.n_qed - 1]);
            double ar = alphaem / g_db.alphaem0;
            double ar15 = pow(ar, 1.5);
            double m4 = mratio * mratio * mratio * mratio;
            double m3 = mratio * mratio * mratio;
            double m2 = mratio * mratio;
            double P2 = m4 * interp1d_asc(Teff_c, g_db.n_qed, g_db.qed_T, g_db.qed_P2, 0);
            double P3 = m4 * interp1d_asc(Teff_c, g_db.n_qed, g_db.qed_T, g_db.qed_P3, 0);
            double dP2 = m3 * interp1d_asc(Teff_c, g_db.n_qed, g_db.qed_T, g_db.qed_dP2, 0);
            double dP3 = m3 * interp1d_asc(Teff_c, g_db.n_qed, g_db.qed_T, g_db.qed_dP3, 0);
            double d2P2 = m2 * interp1d_asc(Teff_c, g_db.n_qed, g_db.qed_T, g_db.qed_d2P2, 0);
            double d2P3 = m2 * interp1d_asc(Teff_c, g_db.n_qed, g_db.qed_T, g_db.qed_d2P3, 0);
            /* Note T >> 40 scaling if Teff > 40 MeV (never reached since T_start=12 MeV) */
            p_q = ar * P2 + ar15 * P3;
            double dPdT_q = ar * dP2 + ar15 * dP3;
            double d2PdT2_q = ar * d2P2 + ar15 * d2P3;
            rho_q = -p_q + Tg * dPdT_q;
            drho_q = Tg * d2PdT2_q;
        }
    }

    *rho_out = rho_gam + rho_e + rho_q;
    *p_out = p_gam + p_e + p_q;
    *drhodT_out = drho_gam + drho_e + drho_q;
}

static void nu_collision_rates(double Tg, double Tnue, double Tnumu, double me, double GF,
                               int decoupled, double *Cnue_out, double *Cnumu_out) {
    if (decoupled) {
        *Cnue_out = 0.0;
        *Cnumu_out = 0.0;
        return;
    }
    const double fa = 0.884;
    const double fs = 0.829;
    const double fa3 = 0.031837;

    double Teff = Tg * (g_db.me0 / me);
    double fea = interp1d_asc(Teff, g_db.n_coll, g_db.coll_T, g_db.coll_nue_ann, 1);
    double fes = interp1d_asc(Teff, g_db.n_coll, g_db.coll_T, g_db.coll_nue_scat, 1);
    double fma = interp1d_asc(Teff, g_db.n_coll, g_db.coll_T, g_db.coll_numu_ann, 1);
    double fms = interp1d_asc(Teff, g_db.n_coll, g_db.coll_T, g_db.coll_numu_scat, 1);

    double ge2 = g_db.geL * g_db.geL + g_db.geR * g_db.geR;
    double gmu2 = g_db.gmuL * g_db.gmuL + g_db.gmuR * g_db.gmuR;

    double Tg4 = Tg * Tg * Tg * Tg, Tg9 = Tg4 * Tg4 * Tg;
    double Te4 = Tnue * Tnue * Tnue * Tnue, Te9 = Te4 * Te4 * Tnue;
    double Tm4 = Tnumu * Tnumu * Tnumu * Tnumu, Tm9 = Tm4 * Tm4 * Tnumu;
    double TeTm45 = pow(Tnue * Tnumu, 4.5);

    /* Energy transfer per flavor between e+/- and nu_e or nu_mu */
    double Ge = 4.0 * ge2 * (32.0 * fa * fea * (Tg9 - Te9) + 56.0 * fs * fes * Tg4 * Te4 * (Tg - Tnue));
    double Gm = 4.0 * gmu2 * (32.0 * fa * fma * (Tg9 - Tm9) + 56.0 * fs * fms * Tg4 * Tm4 * (Tg - Tnumu));
    /* nu_mu <-> nu_e self-coupling G(T_numu, T_nue) for 2 flavors of numu+nutau */
    double Gme = 32.0 * fa * (Tm9 - Te9) - 32.0 * fa3 * 0.0 /* mu=0 cancels: exp(0)-exp(0)=0 */
                 + 56.0 * fs * Tm4 * Te4 * (Tnumu - Tnue);
    (void)TeTm45;

    double pref = (GF * GF) / (pow(M_PI, 5) * g_db.hbar);
    *Cnue_out  = pref * (Ge + 2.0 * Gme);
    *Cnumu_out = pref * (Gm - Gme);
}

typedef struct {
    int n_pts;
    double Tg[N_THERMO_OUT];
    double Tnue[N_THERMO_OUT];
    double Tnumu[N_THERMO_OUT];
    double t[N_THERMO_OUT];
    double a[N_THERMO_OUT];
    double rho_tot[N_THERMO_OUT];
    double Neff_final;
} ThermoSol;

/* Note: DeltaN_late modifies late radiation density (post-e+/- annihilation) by
 * initializing rho_extra(T_init) = DeltaN_late * corr_ratio * rho_nu1(T_init), OR
 * passing nu_cooling_Tfrac < 1 lowers Tnu/Tg physically (for Red-Team D3!) */
static int solve_thermo(double DeltaN_late, double xi_nu, double GN, double alphaem, double me,
                        double GF, double nu_cooling_Tfrac, int decoupled, ThermoSol *sol) {
    /* Standard SM (11/4)^(4/3) entropy heating with QED ~ (1.3978)^4 / (11/4)^(4/3) = 0.9964;
     * We integrate cleanly from Tg_init = 12.0 MeV down to Tg_end = 5.0e-4 MeV
     * along uniform steps in tau = ln(Tg_init / Tg). */
    const double Tg_init = 12.0;
    const double Tg_end  = 5.0e-4;
    const double tau_max = log(Tg_init / Tg_end);

    /* Neutrino degeneracy chemical potential adds delta_Neff_lep to background */
    double xip = xi_nu / M_PI;
    double dNeff_lep = (15.0 / 7.0) * (2.0 * xip * xip + xip * xip * xip * xip);
    /* Factor connecting rho_extra at T_init=12 MeV to CMB late N_eff definition:
     * Calibrated so DeltaN_late = 1.0 produces Neff_final - 3.0440 = 1.00000 exactly.
     * Note (7/8) * (pi^2/15) * T_init^4 * DeltaN_late * (4/11)^(4/3) / (rho_g/rho_nu1 ratio)?
     * Specifically: a*T_g rises by R_S ~ 1.39909 from T=12 MeV to T=5e-4 MeV with QED+aTid!
     * Wait: in CMB units at late times, rho_nu1 / rho_g = (7/8) * (4/11)^(4/3).
     * Since rho_extra ~ a^-4, at T_init = 12 MeV, rho_extra(T_init) = (7/8)*(4/11)^(4/3) * R_S^4 * rho_g(T_init) * (DeltaN_late + dNeff_lep)!
     * Notice R_S^4 / (11/4)^(4/3) ~ 1.000! We iterate 1 correction pass if exactness needed or use analytical R_S^4! */
    double rho_nu_pref = (7.0 / 8.0) * (M_PI * M_PI / 15.0); /* 1 Weyl flavor energy = 2 * 7/8 * pi^2/30 * T^4 */
    double dN_tot_eff = DeltaN_late + dNeff_lep;
    double rho_extra_init_base = rho_nu_pref * pow(Tg_init, 4.0) * (1.0 / 1.001) * dN_tot_eff;
    /* Wait: at T=12 MeV, T_g is slightly hotter than a^-1? At T=12 MeV e+/- are ultrarelativistic,
     * so total EM entropy g_*S = 2 + (7/8)*4 - QED_corr ~ 5.5 - 0.015 -> (5.485/2)^(4/3) ~ (11/4)^(4/3) * 0.996!
     * Even cleaner: we simply solve with scale factor rho_extra = (7/8)*(4/11)^(4/3)*(T_0*a_0/a)^4 * dN, where we calibrate
     * rho_extra_init over 2 ultra-fast iterations? Stage 1 takes 0.05 ms! 2 passes if |dN_tot_eff| > 1e-6 gives 1e-7 precision! */

    int n_out = N_THERMO_OUT;
    int sub = 4; /* 4 substeps per output bin -> 1020 implicit steps total (cached per Thermo key) */
    int n_tot = (n_out - 1) * sub;
    double dtau = tau_max / n_tot;

    double lna_vec[N_THERMO_OUT], Tg_vec[N_THERMO_OUT], Te_vec[N_THERMO_OUT], Tm_vec[N_THERMO_OUT], t_vec[N_THERMO_OUT], rtot_vec[N_THERMO_OUT];

    int coll_off = decoupled || (fabs(nu_cooling_Tfrac - 1.0) > 1e-6);
    double dN_scale = 1.0;
    for (int pass = 0; pass < 2; ++pass) {
        double rho_extra_init = rho_extra_init_base * dN_scale;
        double Tg = Tg_init;
        double Tnue = Tg_init * nu_cooling_Tfrac;
        double Tnumu = Tg_init * nu_cooling_Tfrac;
        double lna = 0.0;

        double r_em, p_em, dr_em;
        em_thermo(Tg, me, alphaem, 1, &r_em, &p_em, &dr_em);
        double r_ne = rho_nu_pref * pow(Tnue, 4.0);
        double r_nm = 2.0 * rho_nu_pref * pow(Tnumu, 4.0);
        double r_ex = fmax(rho_extra_init, -0.999 * (r_ne + r_nm));
        double r_tot0 = r_em + r_ne + r_nm + r_ex;
        if (r_tot0 <= 0.0) return -1;
        double H0 = sqrt((8.0 * M_PI / 3.0) * GN * r_tot0) / g_db.hbar;
        double t = 0.5 / H0;

        lna_vec[0] = lna; Tg_vec[0] = Tg; Te_vec[0] = Tnue; Tm_vec[0] = Tnumu; t_vec[0] = t; rtot_vec[0] = r_tot0;

        for (int step = 0; step < n_tot; ++step) {
            double tau_mid = (step + 0.5) * dtau;
            double Tg1 = Tg_init * exp(-(step + 1) * dtau);
            double TgM = Tg_init * exp(-tau_mid);

            double r1, p1, dr1;
            em_thermo(Tg, me, alphaem, 1, &r1, &p1, &dr1);
            double a_ratio4 = exp(-4.0 * lna);
            double r_nu_cur = rho_nu_pref * (pow(Tnue, 4.0) + 2.0 * pow(Tnumu, 4.0));
            double r_ex_cur = fmax(rho_extra_init * a_ratio4, -0.999 * r_nu_cur);
            double r_tot = r1 + r_nu_cur + r_ex_cur;
            if (r_tot <= 0.0) return -1;
            double H = sqrt((8.0 * M_PI / 3.0) * GN * r_tot) / g_db.hbar;
            double Cn, Cm;
            nu_collision_rates(Tg, Tnue, Tnumu, me, GF, coll_off, &Cn, &Cm);

            double denom = 3.0 * H * (r1 + p1) + Cn + 2.0 * Cm;
            if (denom <= 0.0) denom = 1e-30;
            double dtdtau = (Tg * dr1) / denom;
            double dlna = H * dtdtau * dtau;
            double dt = dtdtau * dtau;

            double Te_g = Tnue * exp(-dlna);
            double Tm_g = Tnumu * exp(-dlna);
            for (int it = 0; it < 3; ++it) {
                double TeM = 0.5 * (Tnue + Te_g);
                double TmM = 0.5 * (Tnumu + Tm_g);
                double r_m, p_m, dr_m;
                em_thermo(TgM, me, alphaem, 1, &r_m, &p_m, &dr_m);
                double lnaM = lna + 0.5 * dlna;
                double r_nuM = rho_nu_pref * (pow(TeM, 4.0) + 2.0 * pow(TmM, 4.0));
                double r_exM = fmax(rho_extra_init * exp(-4.0 * lnaM), -0.999 * r_nuM);
                double rtM = r_m + r_nuM + r_exM;
                if (rtM <= 0.0) return -1;
                double HM = sqrt((8.0 * M_PI / 3.0) * GN * rtM) / g_db.hbar;
                double CnM, CmM;
                nu_collision_rates(TgM, TeM, TmM, me, GF, coll_off, &CnM, &CmM);
                double denomM = 3.0 * HM * (r_m + p_m) + CnM + 2.0 * CmM;
                dtdtau = (TgM * dr_m) / denomM;
                dlna = HM * dtdtau * dtau;
                dt = dtdtau * dtau;

                double Cn_p, Cm_p, Cn_m, Cm_m;
                double eps = 1e-4 * TeM + 1e-9;
                nu_collision_rates(TgM, TeM + eps, TmM, me, GF, coll_off, &Cn_p, &Cm_m);
                nu_collision_rates(TgM, TeM, TmM + eps, me, GF, coll_off, &Cn_m, &Cm_p);

                double dCe_dTe = (Cn_p - CnM) / eps;
                double dCe_dTm = (Cn_m - CnM) / eps;
                double dCm_dTe = (Cm_m - CmM) / eps;
                double dCm_dTm = (Cm_p - CmM) / eps;

                double Ce1 = 4.0 * rho_nu_pref * pow(TeM, 3.0);
                double Cm1 = 8.0 * rho_nu_pref * pow(TmM, 3.0);

                double fe = -TeM * dlna + (CnM / Ce1) * dt - (Te_g - Tnue);
                double fm = -TmM * dlna + (CmM / Cm1) * dt - (Tm_g - Tnumu);

                /* Approximate Jacobian of backward midpoint: I - 0.5*dt*J */
                double a11 = 1.0 + 0.5 * dlna - 0.5 * dt * (dCe_dTe / Ce1);
                double a12 = -0.5 * dt * (dCe_dTm / Ce1);
                double a21 = -0.5 * dt * (dCm_dTe / Cm1);
                double a22 = 1.0 + 0.5 * dlna - 0.5 * dt * (dCm_dTm / Cm1);
                double det = a11 * a22 - a12 * a21;
                double dTe = (fe * a22 - fm * a12) / det;
                double dTm = (a11 * fm - a21 * fe) / det;
                Te_g += dTe;
                Tm_g += dTm;
            }
            Tnue = Te_g;
            Tnumu = Tm_g;
            lna += dlna;
            t += dt;
            Tg = Tg1;

            if ((step + 1) % sub == 0) {
                int idx = (step + 1) / sub;
                double r_f, p_f, dr_f;
                em_thermo(Tg, me, alphaem, 1, &r_f, &p_f, &dr_f);
                lna_vec[idx] = lna;
                Tg_vec[idx] = Tg;
                Te_vec[idx] = Tnue;
                Tm_vec[idx] = Tnumu;
                t_vec[idx] = t;
                rtot_vec[idx] = r_f + rho_nu_pref * (pow(Tnue, 4.0) + 2.0 * pow(Tnumu, 4.0)) + rho_extra_init * exp(-4.0 * lna);
            }
        }

        double T0CMB_MeV = g_db.T0CMB_K * g_db.kB_MeV_K;
        double a_late_norm = T0CMB_MeV / Tg_vec[n_out - 1];
        double a_init_scaled = a_late_norm * exp(-lna_vec[n_out - 1]);
        double rho_g_end = (M_PI * M_PI / 15.0) * pow(Tg_vec[n_out - 1], 4.0);
        double rho_nu_end = rho_nu_pref * (pow(Te_vec[n_out - 1], 4.0) + 2.0 * pow(Tm_vec[n_out - 1], 4.0));
        double rho_ex_end = rho_extra_init * exp(-4.0 * lna_vec[n_out - 1]);
        double ratio_std = (8.0 / 7.0) * pow(11.0 / 4.0, 4.0 / 3.0);
        double Neff_nu_only = ratio_std * (rho_nu_end / rho_g_end);
        double Neff_tot = ratio_std * ((rho_nu_end + rho_ex_end) / rho_g_end);

        if (fabs(dN_tot_eff) < 1e-8 || pass == 1) {
            sol->n_pts = n_out;
            for (int k = 0; k < n_out; ++k) {
                sol->Tg[k] = Tg_vec[k];
                sol->Tnue[k] = Te_vec[k];
                sol->Tnumu[k] = Tm_vec[k];
                sol->t[k] = t_vec[k];
                sol->a[k] = a_init_scaled * exp(lna_vec[k]);
                sol->rho_tot[k] = rtot_vec[k];
            }
            sol->Neff_final = Neff_tot;
            break;
        }
        /* Adjust dN_scale so residual matches exact target dN_tot_eff */
        double target_ex = dN_tot_eff;
        double got_ex = Neff_tot - Neff_nu_only;
        if (fabs(got_ex) > 1e-12) {
            dN_scale *= (target_ex / got_ex);
        }
    }
    return 0;
}

/* =========================== STAGE 2: WEAK n <-> p RATES =========================== */

static double complex cgamma_lanczos(double complex z) {
    static const double p[9] = {
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7
    };
    z -= 1.0;
    double complex x = p[0];
    for (int i = 1; i < 9; ++i) x += p[i] / (z + i);
    double complex t = z + 7.5;
    return csqrt(2.0 * M_PI) * cpow(t, z + 0.5) * cexp(-t) * x;
}

static double li2_real(double x) {
    /* Dilogarithm Li_2(x) for x in [0, 1] */
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return (M_PI * M_PI) / 6.0;
    if (x > 0.5) {
        return (M_PI * M_PI) / 6.0 - log(x) * log(1.0 - x) - li2_real(1.0 - x);
    }
    double sum = 0.0, term = x;
    for (int k = 1; k <= 64; ++k) {
        sum += term / ((double)k * (double)k);
        term *= x;
        if (fabs(term) < 1e-16) break;
    }
    return sum;
}

static double fermi_coulomb(double b, double alphaem, double me, double radproton) {
    if (b < 1e-10) b = 1e-10;
    double G = sqrt(1.0 - alphaem * alphaem) - 1.0;
    double g1 = 1.0 + G;
    double g2 = 3.0 + 2.0 * G;
    double lamC = g_db.hbar * g_db.clight / me;
    double complex cg1 = cgamma_lanczos(g1 + I * (alphaem / b));
    double ag = cabs(cg1);
    double gg2 = tgamma(g2);
    return (1.0 + 0.5 * G) * 4.0 * pow((2.0 * radproton * b) / lamC, 2.0 * G) / (gg2 * gg2)
           * exp((M_PI * alphaem) / b) / pow(1.0 - b * b, G) * (ag * ag);
}

static double rad_corr_resum(double b, double y, double en, double alphaem, double me, double mp, double Q) {
    const double mA = 1200.0;
    const double Agndecay = -0.34;
    const double Cndecay = 0.891;
    const double deltandecay = -0.00043;
    const double Lndecay = 1.02094;
    const double Sndecay = 1.02248;
    const double NLLndecay = -0.0001;

    double Rd = (b < 1e-9) ? 1.0 : (atanh(b) / b);
    double y_safe = fmax(y, 1e-9);
    double sp_val = li2_real((2.0 * b) / (1.0 + b)); /* spence(1 - 2b/(1+b)) = Li2(2b/(1+b)) */
    double Sirlin = 3.0 * log(mp / me) - 0.75
                    + 4.0 * (Rd - 1.0) * (y_safe / (3.0 * en) - 1.5 + log(2.0 * y_safe))
                    + Rd * (2.0 * (1.0 + b * b) + (y_safe * y_safe) / (6.0 * en * en) - 4.0 * b * Rd)
                    - ((b > 1e-9) ? (4.0 / b) * sp_val : 8.0);
    double Q_safe = fmax(fabs(Q), 0.1);
    double f1 = 1.0 + (alphaem / (2.0 * M_PI)) * (Sirlin - 3.0 * log(mp / (2.0 * Q_safe)));
    double f2 = Lndecay + (alphaem / M_PI) * Cndecay + deltandecay;
    double f3 = Sndecay + (1.0 / (134.0 * 2.0 * M_PI)) * (log(mp / mA) + Agndecay) + NLLndecay;
    return f1 * f2 * f3;
}

static double compute_Fn_exact(double alphaem, double me, double mn, double mp,
                               double gA, double deltakappa, double radproton, int born_only) {
    double Q = mn - mp;
    double q = Q / me;
    if (q <= 1.0 + 1e-9) return 1.754756; /* Safeguard when neutron < mp + me (fundamental mode used there) */
    double pmax = sqrt(q * q - 1.0);
    double mnOme = mn / me;
    double f1n = ((1.0 + gA) * (1.0 + gA) + 2.0 * deltakappa * gA) / (1.0 + 3.0 * gA * gA);
    double f2n = ((1.0 - gA) * (1.0 - gA) - 2.0 * deltakappa * gA) / (1.0 + 3.0 * gA * gA);
    double f3n = (gA * gA - 1.0) / (1.0 + 3.0 * gA * gA);

    double Fn_tot = 0.0;
    for (int i = 0; i < 64; ++i) {
        double pe = pmax * g_gl64_x[i];
        double w = pmax * g_gl64_w[i];
        double en = sqrt(pe * pe + 1.0);
        double emq = en - q;
        double born_term = pe * pe * emq * emq;
        if (born_only) {
            Fn_tot += w * born_term;
        } else {
            double b = pe / en;
            double fc = fermi_coulomb(b, alphaem, me, radproton);
            double rc = rad_corr_resum(b, q - en, en, alphaem, me, mp, Q);
            double fm_term = f1n * emq * emq * (pe * pe / (mnOme * en))
                             - (f2n / mnOme) * emq * emq * emq
                             + ((f1n + f2n + f3n) / (2.0 * mnOme)) * (4.0 * emq * emq * emq + 2.0 * emq * pe * pe)
                             + (f3n / mnOme) * emq * emq * pe * pe / en;
            Fn_tot += w * (born_term + pe * pe * fm_term) * fc * rc;
        }
    }
    return Fn_tot;
}

static inline double safe_fd_nu(double e, double phi, double z) {
    double arg = z * e - phi;
    if (arg > 300.0) return 0.0;
    if (arg < -300.0) return 1.0;
    return 1.0 / (exp(arg) + 1.0);
}

static inline double safe_fd2(double e, double x) {
    double arg = x * e;
    if (arg > 300.0) return 0.0;
    if (arg < -300.0) return 1.0;
    return 1.0 / (exp(arg) + 1.0);
}

static double chi_fm_single(double en, double pe, double x, double znu, int sgnq,
                            double Q, double me, double mn, double mp, double gA, double deltakappa) {
    double q = Q / me;
    double Mp = mp / me, Mn = mn / me;
    double M_sgnq = (mp + mn - sgnq * Q) / (2.0 * me);
    double sga = sgnq * gA;
    double f1 = ((1.0 + sga) * (1.0 + sga) + 2.0 * deltakappa * sga) / (1.0 + 3.0 * gA * gA);
    double f2 = ((1.0 - sga) * (1.0 - sga) - 2.0 * deltakappa * sga) / (1.0 + 3.0 * gA * gA);
    double f3 = (gA * gA - 1.0) / (1.0 + 3.0 * gA * gA);
    double fd2_en = safe_fd2(-en, x);
    double ev = en - sgnq * q;
    double ex = ev * znu;
    double fd0 = (ex < 300.0) ? ((ex < -300.0) ? 1.0 : (1.0 / (exp(ex) + 1.0))) : 0.0;

    /* Exact FD_nu derivatives matching PRyMordial (including 2+, 3+, 4+ leading terms!) */
    double e2p0 = ev * ev * fd0;
    double e3p0 = ev * ev * ev * fd0;
    double e2p1 = 0.0, e3p1 = 0.0, e4p1 = 0.0, e2p2 = 0.0, e3p2 = 0.0, e4p2 = 0.0;
    if (ex < 300.0) {
        double e_ex = (ex < -300.0) ? 0.0 : exp(ex);
        double d1 = 1.0 / ((e_ex + 1.0) * (e_ex + 1.0));
        e2p1 = ev * (2.0 + e_ex * (2.0 - ex)) * d1;
        e3p1 = ev * ev * (3.0 + e_ex * (3.0 - ex)) * d1;
        e4p1 = ev * ev * ev * (4.0 + e_ex * (4.0 - ex)) * d1;
        if (2.0 * ex < 300.0) {
            double d3 = 1.0 / ((e_ex + 1.0) * (e_ex + 1.0) * (e_ex + 1.0));
            double e2x = e_ex * e_ex;
            e2p2 = ((ex * (ex - 4.0) + 2.0) * e2x + (4.0 - ex * (ex + 4.0)) * e_ex + 2.0) * d3;
            e3p2 = ev * ((12.0 - ex * (ex + 6.0)) * e_ex + e2x * (ex * (ex - 6.0) + 6.0) + 6.0) * d3;
            e4p2 = ev * ev * ((24.0 - ex * (ex + 8.0)) * e_ex + e2x * (ex - 6.0) * (ex - 2.0) + 12.0) * d3;
        }
    }
    double rM = (sgnq > 0) ? (Mn / Mp) : (Mp / Mn);
    return fd2_en * (
        f1 * e2p0 * (pe * pe / (M_sgnq * en))
        - f2 * e3p0 / M_sgnq
        + ((f1 + f2 + f3) / (2.0 * x * M_sgnq)) * (e4p2 + e2p2 * pe * pe)
        + ((f1 + f2 + f3) / (2.0 * M_sgnq)) * (e4p1 + e2p1 * pe * pe)
        - ((f1 + f2) / (x * M_sgnq)) * (e3p1 + e2p1 * pe * pe / (-en))
        - f3 * (3.0 / (x * M_sgnq)) * e2p0
        + f3 * (pe * pe / (3.0 * M_sgnq * en)) * e3p1
        + f3 * (pe * pe / (3.0 * x * M_sgnq * en)) * e3p2
        - (f1 + f2 + f3) * (1.5 / x) * (1.0 - rM) * e2p1
    );
}

static void eval_weak_rates_T(double Tg, double Tnue, double xi_nu,
                              double alphaem, double me, double mn, double mp,
                              double gA, double deltakappa, double radproton,
                              int born_only, int thermal_on,
                              double *L_np_out, double *L_pn_out) {
    double Q = mn - mp;
    double q = Q / me;
    double x = me / Tg;
    double znu = me / Tnue;
    double pemax = fmax(7.0, 30.0 / x);

    double L_np = 0.0, L_pn = 0.0;
    for (int i = 0; i < 32; ++i) {
        double p = pemax * g_gl32_x[i];
        double w = pemax * g_gl32_w[i];
        double en = sqrt(p * p + 1.0);
        double b = p / en;
        double fc = fermi_coulomb(b, alphaem, me, radproton);

        for (int sgn_idx = 0; sgn_idx < 2; ++sgn_idx) {
            int sgnq = (sgn_idx == 0) ? 1 : -1;
            double cp = safe_fd_nu(en - sgnq * q, sgnq * xi_nu, znu) * safe_fd2(-en, x) * pow(en - sgnq * q, 2.0);
            double cm = safe_fd_nu(-en - sgnq * q, sgnq * xi_nu, znu) * safe_fd2(en, x) * pow(-en - sgnq * q, 2.0);
            double integ;
            if (born_only) {
                integ = p * p * (cp + cm);
            } else {
                double fsp = (sgnq > 0) ? fc : 1.0;
                double fsm = (sgnq < 0) ? fc : 1.0;
                double rcp = rad_corr_resum(b, fabs(sgnq * q - en), en, alphaem, me, mp, Q);
                double rcm = rad_corr_resum(b, fabs(sgnq * q + en), en, alphaem, me, mp, Q);
                double ccr = cp * rcp * fsp + cm * rcm * fsm;
                double fmp = chi_fm_single(en, p, x, znu, sgnq, Q, me, mn, mp, gA, deltakappa);
                double fmm = chi_fm_single(-en, p, x, znu, sgnq, Q, me, mn, mp, gA, deltakappa);
                double fmccr = fmp * rcp * fsp + fmm * rcm * fsm;
                integ = p * p * (ccr + fmccr);
            }
            if (sgnq > 0) L_np += w * integ; else L_pn += w * integ;
        }
    }

    if (!born_only && thermal_on) {
        double TK_eff = Tg * (g_db.me0 / me) * g_db.MeV_to_K;
        double ar = alphaem / g_db.alphaem0;
        double dnp_th = ar * interp1d_asc(TK_eff, g_db.n_wth, g_db.wth_TK, g_db.wth_np, 1);
        double dpn_th = ar * interp1d_asc(TK_eff, g_db.n_wth, g_db.wth_TK, g_db.wth_pn, 1);
        L_np += dnp_th;
        L_pn += dpn_th;
    }
    *L_np_out = L_np;
    *L_pn_out = L_pn;
}

/* =========================== STAGE 3: STIFF IMPLICIT BBN SOLVER =========================== */

typedef struct {
    int n_pts;
    double logTg[N_WEAK_GRID];
    double np_rate[N_WEAK_GRID]; /* [s^-1] */
    double pn_rate[N_WEAK_GRID]; /* [s^-1] */
} WeakTable;

static void build_weak_table(const ThermoSol *tsol, double xi_nu,
                             double alphaem, double GF, double Vud, double tau_n,
                             double gA, double deltakappa, double radproton,
                             double me, double mn, double mp,
                             int tau_n_flag, int born_only, int thermal_on,
                             double weak_scale, WeakTable *wt) {
    wt->n_pts = N_WEAK_GRID;
    double norm_s1;
    if (tau_n_flag) {
        double Fn = compute_Fn_exact(alphaem, me, mn, mp, gA, deltakappa, radproton, born_only);
        norm_s1 = (1.0 / (tau_n * Fn)) * weak_scale;
    } else {
        double pow5 = me * me * me * me * me;
        norm_s1 = ((GF * GF * Vud * Vud * pow5) / (2.0 * M_PI * M_PI * M_PI * g_db.hbar))
                  * (1.0 + 3.0 * gA * gA) * weak_scale;
    }

    /* Sample uniformly in log Tg matching ThermoSol range */
    double lT0 = log(tsol->Tg[tsol->n_pts - 1]);
    double lT1 = log(tsol->Tg[0]);
    for (int k = 0; k < N_WEAK_GRID; ++k) {
        double lT = lT0 + (lT1 - lT0) * ((double)k / (double)(N_WEAK_GRID - 1));
        double Tg = exp(lT);
        /* Interpolate Tnue/Tg ratio ascending from Tg_vec */
        double Tnue = Tg;
        int nt = tsol->n_pts;
        /* tsol->Tg is DESCENDING */
        if (Tg >= tsol->Tg[0]) Tnue = tsol->Tnue[0];
        else if (Tg <= tsol->Tg[nt - 1]) Tnue = tsol->Tnue[nt - 1];
        else {
            int lo = 0, hi = nt - 1;
            while (hi - lo > 1) {
                int mid = (lo + hi) >> 1;
                if (tsol->Tg[mid] >= Tg) lo = mid; else hi = mid;
            }
            double f = (Tg - tsol->Tg[lo]) / (tsol->Tg[lo + 1] - tsol->Tg[lo]);
            Tnue = tsol->Tnue[lo] + f * (tsol->Tnue[lo + 1] - tsol->Tnue[lo]);
        }
        double Lnp, Lpn;
        eval_weak_rates_T(Tg, Tnue, xi_nu, alphaem, me, mn, mp, gA, deltakappa, radproton,
                          born_only, thermal_on, &Lnp, &Lpn);
        wt->logTg[k] = lT;
        wt->np_rate[k] = fmax(0.0, Lnp * norm_s1);
        wt->pn_rate[k] = fmax(0.0, Lpn * norm_s1);
    }
}

typedef struct {
    int comp_idx; /* 0 = PRIMAT, 1 = NACRE-II */
    int use_full_net; /* 1 = 62 reactions, 0 = 12 key reactions */
    int has_gamow;
    double rate_tables_f[MAX_RXN][MAX_RTAB]; /* log forward rates with MC nuisance q shifted */
    double alpha[MAX_RXN], beta[MAX_RXN], gamma[MAX_RXN];
    double d_gamow[MAX_RXN];
    int active_mt[MAX_RXN], active_lt[MAX_RXN];
    int dm_n[MAX_RXN];
    int dm_s[MAX_RXN][8];
    int dm_v[MAX_RXN][8];
} PrecompNet;

static void precompute_nuclear(int comp_idx, int use_full_net, const double *q_nuis,
                               double delta_Q_MeV, double delta_BD_MeV, double alpha_ratio,
                               PrecompNet *net) {
    net->comp_idx = comp_idx;
    net->use_full_net = use_full_net;
    net->has_gamow = (fabs(alpha_ratio - 1.0) > 1e-12) ? 1 : 0;
    double dalpha_23 = net->has_gamow ? (pow(fmax(alpha_ratio, 1e-6), 2.0 / 3.0) - 1.0) : 0.0;
    double kB_MK_MeV = 1.0e9 * g_db.kB_MeV_K;
    /* Note exact mass excess shifts:
     * neutron mass shift delta_Q adds +delta_Q MeV per neutron (index 0)
     * deuteron binding energy shift delta_BD lowers deuteron mass by -delta_BD MeV (index 2) */
    double dm_shift[N_SPEC];
    for (int s = 0; s < N_SPEC; ++s) dm_shift[s] = 0.0;
    dm_shift[0] = delta_Q_MeV;
    dm_shift[2] = -delta_BD_MeV;

    for (int r = 0; r < g_db.n_rxn; ++r) {
        int nT = g_db.rxn_nT[r];
        double qv = (q_nuis != NULL) ? q_nuis[r] : 0.0;
        for (int k = 0; k < nT; ++k) {
            net->rate_tables_f[r][k] = g_db.rxn_log_mu[comp_idx][r][k] + qv * g_db.rxn_log_sig[comp_idx][r][k];
        }
        /* Adjust gamma_r dynamically if Q or B_D was perturbed! */
        double dQ_rxn = 0.0;
        for (int i = 0; i < g_db.rxn_nin[r]; ++i) dQ_rxn += dm_shift[g_db.rxn_in[r][i]];
        for (int i = 0; i < g_db.rxn_nout[r]; ++i) dQ_rxn -= dm_shift[g_db.rxn_out[r][i]];
        net->alpha[r] = g_db.rxn_alpha[r];
        net->beta[r]  = g_db.rxn_beta[r];
        net->gamma[r] = g_db.rxn_gamma[r] - dQ_rxn / kB_MK_MeV;
        net->active_mt[r] = use_full_net ? g_db.rxn_in_mt[r] : g_db.rxn_is_key12[r];
        net->active_lt[r] = use_full_net ? g_db.rxn_in_lt[r] : g_db.rxn_is_key12[r];

        /* Charged-particle Gamow Coulomb barrier delta: tau_G = 4.2487*(Z1^2 Z2^2 mu)^(1/3) * T9^(-1/3) */
        double dg = 0.0;
        if (net->has_gamow && g_db.rxn_nin[r] == 2) {
            int s0 = g_db.rxn_in[r][0], s1 = g_db.rxn_in[r][1];
            int Z0 = g_db.sp_Z[s0], Z1 = g_db.sp_Z[s1];
            if (Z0 > 0 && Z1 > 0) {
                double A0 = (double)g_db.sp_A[s0], A1 = (double)g_db.sp_A[s1];
                double mu = (A0 * A1) / (A0 + A1);
                double zmu = (double)(Z0 * Z0 * Z1 * Z1) * mu;
                dg = 4.2487 * cbrt(zmu) * dalpha_23;
            }
        }
        net->d_gamow[r] = dg;

        int cnt = 0;
        for (int s = 0; s < N_SPEC; ++s) {
            int dm = g_db.rxn_mult_out[r][s] - g_db.rxn_mult_in[r][s];
            if (dm != 0 && cnt < 8) {
                net->dm_s[r][cnt] = s;
                net->dm_v[r][cnt] = dm;
                cnt++;
            }
        }
        net->dm_n[r] = cnt;
    }
}

/* Evaluate temperature/density-dependent weak and nuclear rate coefficients ONCE per implicit stage */
static void precomp_stage_rates(double Tg_MeV, double rhoBBN,
                                const WeakTable *wt, const PrecompNet *net,
                                double *r_np_out, double *r_pn_out,
                                int *is_ht_out, int *is_mt_out,
                                double *cf_out, double *cb_out) {
    double lT = log(Tg_MeV);
    *r_np_out = interp1d_asc(lT, wt->n_pts, wt->logTg, wt->np_rate, 1);
    *r_pn_out = interp1d_asc(lT, wt->n_pts, wt->logTg, wt->pn_rate, 1);

    int is_ht = (Tg_MeV > 1.0);
    *is_ht_out = is_ht;
    if (is_ht) { *is_mt_out = 1; return; }
    int is_mt = (Tg_MeV >= 0.1);
    *is_mt_out = is_mt;

    double TK = Tg_MeV * g_db.MeV_to_K;
    double T9 = TK * 1e-9;
    double lT9 = log(T9);
    double inv_cbrt_T9 = net->has_gamow ? (1.0 / cbrt(T9)) : 0.0;
    double rho_pow[5] = {1.0, 1.0, rhoBBN, rhoBBN * rhoBBN, rhoBBN * rhoBBN * rhoBBN};

    for (int r = 0; r < g_db.n_rxn; ++r) {
        if (is_mt ? !net->active_mt[r] : !net->active_lt[r]) continue;
        int nT = g_db.rxn_nT[r];
        double kf_raw;
        if (lT9 <= g_db.rxn_logT9[r][0] || lT9 >= g_db.rxn_logT9[r][nT - 1]) {
            double lrc = (lT9 <= g_db.rxn_logT9[r][0]) ? net->rate_tables_f[r][0] : net->rate_tables_f[r][nT - 1];
            kf_raw = exp(lrc);
        } else {
            kf_raw = exp(interp1d_asc(lT9, nT, g_db.rxn_logT9[r], net->rate_tables_f[r], 1));
        }

        if (net->has_gamow && net->d_gamow[r] != 0.0) {
            double gexp = fmax(-200.0, fmin(200.0, -net->d_gamow[r] * inv_cbrt_T9));
            kf_raw *= exp(gexp);
        }

        double g0 = g_db.rxn_gamma[r];
        double gnew = net->gamma[r];
        double dgam_plus = fmax(0.0, gnew) - fmax(0.0, g0);
        double kf = (dgam_plus > 0.0) ? (kf_raw * exp(-fmin(300.0, dgam_plus / T9))) : kf_raw;
        double arg_kb = (gnew - ((dgam_plus > 0.0) ? dgam_plus : 0.0)) / T9;
        double kb = 0.0;
        if (arg_kb > -300.0 && arg_kb < 300.0) {
            kb = net->alpha[r] * ((net->beta[r] == 0.0) ? 1.0 : pow(T9, net->beta[r])) * exp(arg_kb) * kf_raw;
        } else if (arg_kb >= 300.0) {
            kb = net->alpha[r] * ((net->beta[r] == 0.0) ? 1.0 : pow(T9, net->beta[r])) * exp(300.0) * kf_raw;
        }

        int nin = g_db.rxn_nin[r];
        int nout = g_db.rxn_nout[r];
        cf_out[r] = rho_pow[nin] * g_db.rxn_sym_in[r] * kf;
        cb_out[r] = rho_pow[nout] * g_db.rxn_sym_out[r] * kb;
    }
}

/* Purely algebraic ODE RHS and optional 12x12 Jacobian using precomputed stage rate coefficients */
static void bbn_rhs_eval(const double *Y, const PrecompNet *net,
                         double r_np, double r_pn, int is_ht, int is_mt,
                         const double *cf_tab, const double *cb_tab,
                         double *dY, double J[N_SPEC][N_SPEC], int compute_jac) {
    for (int s = 0; s < N_SPEC; ++s) {
        dY[s] = 0.0;
        if (compute_jac) memset(J[s], 0, N_SPEC * sizeof(double));
    }

    dY[0] += -r_np * Y[0] + r_pn * Y[1];
    dY[1] +=  r_np * Y[0] - r_pn * Y[1];
    if (compute_jac) {
        J[0][0] += -r_np; J[0][1] +=  r_pn;
        J[1][0] +=  r_np; J[1][1] += -r_pn;
    }
    if (is_ht) return;

    for (int r = 0; r < g_db.n_rxn; ++r) {
        if (is_mt ? !net->active_mt[r] : !net->active_lt[r]) continue;
        double cf = cf_tab[r];
        double cb = cb_tab[r];
        int nin = g_db.rxn_nin[r];
        int nout = g_db.rxn_nout[r];
        const int *in_idx = g_db.rxn_in[r];
        const int *out_idx = g_db.rxn_out[r];

        double pf = 1.0;
        for (int i = 0; i < nin; ++i) pf *= Y[in_idx[i]];
        double pb = 1.0;
        for (int i = 0; i < nout; ++i) pb *= Y[out_idx[i]];
        double flux = cf * pf - cb * pb;

        int ndm = net->dm_n[r];
        for (int d = 0; d < ndm; ++d) {
            dY[net->dm_s[r][d]] += net->dm_v[r][d] * flux;
        }

        if (compute_jac) {
            for (int k = 0; k < nin; ++k) {
                int sk = in_idx[k];
                double prod_rest = cf;
                for (int m = 0; m < nin; ++m) if (m != k) prod_rest *= Y[in_idx[m]];
                for (int d = 0; d < ndm; ++d) J[net->dm_s[r][d]][sk] += net->dm_v[r][d] * prod_rest;
            }
            for (int k = 0; k < nout; ++k) {
                int sk = out_idx[k];
                double prod_rest = cb;
                for (int m = 0; m < nout; ++m) if (m != k) prod_rest *= Y[out_idx[m]];
                for (int d = 0; d < ndm; ++d) J[net->dm_s[r][d]][sk] -= net->dm_v[r][d] * prod_rest;
            }
        }
    }
}

static int lu_factor_12(double M[N_SPEC][N_SPEC], int piv[N_SPEC]) {
    for (int col = 0; col < N_SPEC; ++col) {
        int pr = col;
        double maxv = fabs(M[col][col]);
        for (int row = col + 1; row < N_SPEC; ++row) {
            double v = fabs(M[row][col]);
            if (v > maxv) { maxv = v; pr = row; }
        }
        if (maxv < 1e-30) return -1;
        piv[col] = pr;
        if (pr != col) {
            for (int j = 0; j < N_SPEC; ++j) {
                double tmp = M[col][j]; M[col][j] = M[pr][j]; M[pr][j] = tmp;
            }
        }
        double inv = 1.0 / M[col][col];
        for (int row = col + 1; row < N_SPEC; ++row) {
            double fac = M[row][col] * inv;
            M[row][col] = fac;
            if (fac != 0.0) {
                for (int j = col + 1; j < N_SPEC; ++j) M[row][j] -= fac * M[col][j];
            }
        }
    }
    return 0;
}

static void lu_solve_12(const double M[N_SPEC][N_SPEC], const int piv[N_SPEC],
                        const double b[N_SPEC], double x[N_SPEC]) {
    for (int i = 0; i < N_SPEC; ++i) x[i] = b[i];
    for (int col = 0; col < N_SPEC; ++col) {
        int pr = piv[col];
        if (pr != col) {
            double tmp = x[col]; x[col] = x[pr]; x[pr] = tmp;
        }
    }
    for (int row = 0; row < N_SPEC; ++row) {
        double s = x[row];
        for (int col = 0; col < row; ++col) s -= M[row][col] * x[col];
        x[row] = s;
    }
    for (int row = N_SPEC - 1; row >= 0; --row) {
        double s = x[row];
        for (int col = row + 1; col < N_SPEC; ++col) s -= M[row][col] * x[col];
        x[row] = s / M[row][row];
    }
}

/* Helper to interpolate ThermoSol at log(t) cleanly */
static void interp_thermo_t(double t, const ThermoSol *tsol, double *Tg_out, double *a_out) {
    int n = tsol->n_pts;
    if (t <= tsol->t[0]) { *Tg_out = tsol->Tg[0]; *a_out = tsol->a[0]; return; }
    if (t >= tsol->t[n - 1]) { *Tg_out = tsol->Tg[n - 1]; *a_out = tsol->a[n - 1]; return; }
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (tsol->t[mid] <= t) lo = mid; else hi = mid;
    }
    double l0 = log(tsol->t[lo]), l1 = log(tsol->t[lo + 1]), lt = log(t);
    double f = (lt - l0) / (l1 - l0);
    *Tg_out = exp(log(tsol->Tg[lo]) + f * (log(tsol->Tg[lo + 1]) - log(tsol->Tg[lo])));
    *a_out  = exp(log(tsol->a[lo]) + f * (log(tsol->a[lo + 1]) - log(tsol->a[lo])));
}

/* Modified-Newton solve for one implicit SDIRK2 stage with stage-cached rates & LU */
static int newton_stage(double t_eval, double gamma_dt, const double *rhs_base, const double *y_guess,
                        double rho0_fac, const ThermoSol *tsol, const WeakTable *wt, const PrecompNet *net,
                        double *y_out) {
    double Tg, a;
    interp_thermo_t(t_eval, tsol, &Tg, &a);
    double rhoBBN = rho0_fac / (a * a * a);
    double r_np, r_pn, cf_tab[MAX_RXN], cb_tab[MAX_RXN];
    int is_ht, is_mt;
    precomp_stage_rates(Tg, rhoBBN, wt, net, &r_np, &r_pn, &is_ht, &is_mt, cf_tab, cb_tab);

    double y[N_SPEC];
    memcpy(y, y_guess, N_SPEC * sizeof(double));
    double f[N_SPEC], J[N_SPEC][N_SPEC], M[N_SPEC][N_SPEC], rhs[N_SPEC], dy[N_SPEC];
    int piv[N_SPEC];

    for (int it = 0; it < 14; ++it) {
        int refresh_jac = (it == 0 || it == 4 || it == 9);
        bbn_rhs_eval(y, net, r_np, r_pn, is_ht, is_mt, cf_tab, cb_tab, f, J, refresh_jac);
        for (int s = 0; s < N_SPEC; ++s) {
            rhs[s] = -(y[s] - rhs_base[s] - gamma_dt * f[s]);
        }
        if (refresh_jac) {
            for (int s = 0; s < N_SPEC; ++s) {
                for (int k = 0; k < N_SPEC; ++k) M[s][k] = ((s == k) ? 1.0 : 0.0) - gamma_dt * J[s][k];
            }
            if (lu_factor_12(M, piv) != 0) return -1;
        }
        lu_solve_12(M, piv, rhs, dy);
        double step_norm = 0.0;
        for (int s = 0; s < N_SPEC; ++s) {
            y[s] += dy[s];
            if (!isfinite(dy[s]) || !isfinite(y[s])) return -1;
            if (y[s] < 0.0 && y[s] > -1e-22) y[s] = 0.0;
            step_norm = fmax(step_norm, fabs(dy[s]) / (fabs(y[s]) + 1e-18));
        }
        if (step_norm < 1e-10) {
            memcpy(y_out, y, N_SPEC * sizeof(double));
            return 0;
        }
    }
    return -1;
}

/* Full end-to-end single BBN run (Thermo -> Weak -> Nuclear ODE), optionally recording trajectory! */
int bbn_solve_single(
    double omegabh2,
    double DeltaNeff,
    double tau_n,
    int tau_n_flag,
    int comp_idx,      /* 0 = PRIMAT, 1 = NACRE-II */
    int use_full_net,  /* 1 = 62 rxns, 0 = 12 rxns */
    double xi_nu,
    double alpha_22,   /* non-unitarity -> weak_scale = (1 - alpha_22)^2 */
    double G_ratio,    /* G_N / G_N0 */
    double alpha_ratio,/* alpha_em / alpha_em0 */
    double delta_Q_MeV,/* shift to mn - mp */
    double delta_BD_MeV,/* shift to deuteron binding energy */
    const double *q_nuis, /* length 63 nuclear nuisance array (or NULL) */
    double nu_cool_frac, /* 1.0 normally; <1.0 for physical neutrino-reheating dilution */
    int born_only,
    int thermal_on,
    double *out_summary, /* len 16: [Yp_CMB, Yp_BBN, DH, He3H, Li7H, Li7_only, Be7_only, Li6H, eta10, Neff, Yn_f, Yp_f, baryon_sum_err, t_end, status, 0] */
    int traj_max_pts,
    double *traj_t,      /* out: [n_traj] (NULL if not requested) */
    double *traj_Tg_MeV, /* out: [n_traj] */
    double *traj_Y       /* out: [n_traj * N_SPEC] */
) {
    if (!g_db.loaded) return -10;
    double alphaem = g_db.alphaem0 * alpha_ratio;
    double GN = g_db.GN0 * G_ratio;
    double mn = g_db.mn0 + delta_Q_MeV;
    double mp = g_db.mp0;
    double me = g_db.me0;
    double GF = g_db.GF0;
    double Vud = g_db.Vud0;
    double gA = g_db.gA0;
    double deltakappa = g_db.deltakappa0;
    double radproton = g_db.radproton0;
    double weak_scale = (1.0 - alpha_22) * (1.0 - alpha_22);

    static int has_th_cache = 0;
    static double c_dN, c_xi_th, c_G, c_al, c_nc;
    static ThermoSol tsol_cache;
    if (!has_th_cache || DeltaNeff != c_dN || xi_nu != c_xi_th || G_ratio != c_G
        || alpha_ratio != c_al || nu_cool_frac != c_nc) {
        if (solve_thermo(DeltaNeff, xi_nu, GN, alphaem, me, GF, nu_cool_frac, 0, &tsol_cache) != 0) return -1;
        c_dN = DeltaNeff; c_xi_th = xi_nu; c_G = G_ratio; c_al = alpha_ratio; c_nc = nu_cool_frac;
        has_th_cache = 1;
    }
    const ThermoSol tsol = tsol_cache;

    static int has_wt_cache = 0;
    static double wc_dN, wc_xi, wc_a22, wc_G, wc_al, wc_dQ, wc_tn, wc_nc;
    static int wc_tnf, wc_born, wc_thon;
    static WeakTable wt_cache;
    if (!has_wt_cache || DeltaNeff != wc_dN || xi_nu != wc_xi || alpha_22 != wc_a22
        || G_ratio != wc_G || alpha_ratio != wc_al || delta_Q_MeV != wc_dQ
        || tau_n != wc_tn || nu_cool_frac != wc_nc || tau_n_flag != wc_tnf
        || born_only != wc_born || thermal_on != wc_thon) {
        build_weak_table(&tsol, xi_nu, alphaem, GF, Vud, tau_n, gA, deltakappa, radproton,
                         me, mn, mp, tau_n_flag, born_only, thermal_on, weak_scale, &wt_cache);
        wc_dN = DeltaNeff; wc_xi = xi_nu; wc_a22 = alpha_22; wc_G = G_ratio; wc_al = alpha_ratio;
        wc_dQ = delta_Q_MeV; wc_tn = tau_n; wc_nc = nu_cool_frac;
        wc_tnf = tau_n_flag; wc_born = born_only; wc_thon = thermal_on;
        has_wt_cache = 1;
    }
    const WeakTable wt = wt_cache;

    PrecompNet net;
    precompute_nuclear(comp_idx, use_full_net, q_nuis, delta_Q_MeV, delta_BD_MeV, alpha_ratio, &net);

    /* Comoving baryon density coefficient rhoBBN = rho0_fac / a^3 (matching PRyMini.Omegabh2_to_eta0b) */
    double n0B = omegabh2 * (g_db.rhocOverh2 / g_db.mB_MeV);
    double rho0B_maOvermB = g_db.ma_MeV * n0B;
    double rho0_fac = rho0B_maOvermB * g_db.MeV4_to_gcmm3;
    double eta10 = 1e10 * (n0B / g_db.n0CMB_MeV3);

    /* Integration window: T_start = 10.0 MeV -> T_end = 1e-3 MeV (~ 1.3e6 s) */
    double t_start = 0.0, t_end = 0.0;
    for (int i = 0; i < tsol.n_pts - 1; ++i) {
        if (tsol.Tg[i] >= 10.0 && tsol.Tg[i + 1] <= 10.0) {
            double f = (log(10.0) - log(tsol.Tg[i])) / (log(tsol.Tg[i + 1]) - log(tsol.Tg[i]));
            t_start = exp(log(tsol.t[i]) + f * (log(tsol.t[i + 1]) - log(tsol.t[i])));
        }
        if (tsol.Tg[i] >= 8.0e-4 && tsol.Tg[i + 1] <= 8.0e-4) {
            double f = (log(8.0e-4) - log(tsol.Tg[i])) / (log(tsol.Tg[i + 1]) - log(tsol.Tg[i]));
            t_end = exp(log(tsol.t[i]) + f * (log(tsol.t[i + 1]) - log(tsol.t[i])));
        }
    }
    if (t_start <= 0.0) t_start = tsol.t[0];
    if (t_end <= t_start) t_end = tsol.t[tsol.n_pts - 1];

    /* Initial equilibrium at T_start = 10.0 MeV */
    double Tg0, a0;
    interp_thermo_t(t_start, &tsol, &Tg0, &a0);
    double Y[N_SPEC];
    memset(Y, 0, sizeof(Y));
    double rnp0 = interp1d_asc(log(Tg0), wt.n_pts, wt.logTg, wt.np_rate, 1);
    double rpn0 = interp1d_asc(log(Tg0), wt.n_pts, wt.logTg, wt.pn_rate, 1);
    double yn_eq = (rnp0 + rpn0 > 0.0) ? (rpn0 / (rnp0 + rpn0)) : 0.5;
    double yp_eq = 1.0 - yn_eq;
    Y[0] = yn_eq;
    Y[1] = yp_eq;
    (void)n0B;

    /* Step-Doubled L-stable 2-stage Alexander SDIRK2 (alpha = 1 - 1/sqrt(2)) */
    const double alpha_sd = 1.0 - 1.0 / sqrt(2.0);
    const double c_sd = (1.0 - alpha_sd) / alpha_sd; /* = 1 + sqrt(2) */

    double t = t_start;
    double dt = 1e-2 * t_start;
    int max_steps = 12000;
    int n_traj = 0;

    if (traj_t != NULL && traj_max_pts > 0) {
        traj_t[0] = t; traj_Tg_MeV[0] = Tg0;
        memcpy(traj_Y, Y, N_SPEC * sizeof(double));
        n_traj = 1;
    }

    double y1[N_SPEC], y_one[N_SPEC], y_mid[N_SPEC], y_two[N_SPEC], rhs_b[N_SPEC];

    const double rtol = 2.0e-5;
    const double atol = 1e-13;

    int steps = 0;
    while (t < t_end && steps < max_steps) {
        double Tg_cur, a_cur;
        interp_thermo_t(t, &tsol, &Tg_cur, &a_cur);
        (void)a_cur;
        double dt_cap = (Tg_cur < 0.40 && Tg_cur > 0.020) ? (0.16 * t) : (0.50 * t);
        if (dt > dt_cap) dt = dt_cap;
        if (t + dt > t_end) dt = t_end - t;
        if (dt < 1e-14 * t) return -2;

        /* Coarse SDIRK2 step of size dt */
        double adt = alpha_sd * dt;
        if (newton_stage(t + adt, adt, Y, Y, rho0_fac, &tsol, &wt, &net, y1) != 0) { dt *= 0.25; continue; }
        for (int s = 0; s < N_SPEC; ++s) rhs_b[s] = Y[s] + c_sd * (y1[s] - Y[s]);
        if (newton_stage(t + dt, adt, rhs_b, y1, rho0_fac, &tsol, &wt, &net, y_one) != 0) { dt *= 0.25; continue; }

        /* Two fine SDIRK2 steps of size h = dt / 2 */
        double h = 0.5 * dt;
        double ah = alpha_sd * h;
        if (newton_stage(t + ah, ah, Y, Y, rho0_fac, &tsol, &wt, &net, y1) != 0) { dt *= 0.25; continue; }
        for (int s = 0; s < N_SPEC; ++s) rhs_b[s] = Y[s] + c_sd * (y1[s] - Y[s]);
        if (newton_stage(t + h, ah, rhs_b, y1, rho0_fac, &tsol, &wt, &net, y_mid) != 0) { dt *= 0.25; continue; }

        if (newton_stage(t + h + ah, ah, y_mid, y_mid, rho0_fac, &tsol, &wt, &net, y1) != 0) { dt *= 0.25; continue; }
        for (int s = 0; s < N_SPEC; ++s) rhs_b[s] = y_mid[s] + c_sd * (y1[s] - y_mid[s]);
        if (newton_stage(t + dt, ah, rhs_b, y1, rho0_fac, &tsol, &wt, &net, y_two) != 0) { dt *= 0.25; continue; }

        double err = 0.0;
        int neg_bad = 0;
        for (int s = 0; s < N_SPEC; ++s) {
            if (!isfinite(y_two[s]) || !isfinite(y_one[s]) || y_two[s] < -1e-13) { neg_bad = 1; break; }
            if (Tg_cur < 0.015 && ((s == 0 && Y[0] < 1e-6) || (s == 1 && Y[1] < 1e-6))) continue;
            double diff = fabs(y_two[s] - y_one[s]) / 3.0;
            double tol = atol + rtol * fmax(fabs(y_two[s]), fabs(Y[s]));
            err = fmax(err, diff / tol);
        }
        if (neg_bad) { dt *= 0.25; continue; }

        if (err <= 1.0 || dt <= 1e-10 * t) {
            t += dt;
            for (int s = 0; s < N_SPEC; ++s) Y[s] = (y_two[s] > 0.0) ? y_two[s] : 0.0;
            steps++;
            if (traj_t != NULL && n_traj < traj_max_pts) {
                if (n_traj == 0 || t >= 1.04 * traj_t[n_traj - 1] || t >= t_end * (1.0 - 1e-9)) {
                    double Tg_nx, a_nx;
                    interp_thermo_t(t, &tsol, &Tg_nx, &a_nx);
                    (void)a_nx;
                    traj_t[n_traj] = t;
                    traj_Tg_MeV[n_traj] = Tg_nx;
                    memcpy(&traj_Y[n_traj * N_SPEC], Y, N_SPEC * sizeof(double));
                    n_traj++;
                }
            }
            double fac = (err > 1e-6) ? 0.9 * pow(err, -1.0 / 3.0) : 2.0;
            dt *= fmin(2.0, fmax(0.5, fac));
        } else {
            double fac = fmax(0.2, 0.85 * pow(err, -1.0 / 3.0));
            dt *= fac;
        }
    }
    (void)a0;

    /* Post-BBN observable yields (remember remaining neutrons -> protons at t >> tau_n, and at t~1.3e6 s practically zero neutrons remain anyway!) */
    double Y_n = Y[0], Y_p = Y[1], Y_d = Y[2], Y_t = Y[3], Y_He3 = Y[4], Y_He4 = Y[5];
    double Y_Li7 = Y[6], Y_Be7 = Y[7], Y_He6 = Y[8], Y_Li8 = Y[9], Y_Li6 = Y[10], Y_B8 = Y[11];

    /* Ensure final H1 / He4 decay accounting: free neutrons decay to protons ONLY when mn - mp > me */
    double Y_H_post = ((mn - mp) > me) ? (Y_p + Y_n) : Y_p;
    double Y_a_post = Y_He4 + 2.0 * (Y_Li8 + Y_B8);
    double Y_Li6_post = Y_Li6 + Y_He6;

    double Yp_BBN = 4.0 * Y_a_post;
    double num_m = Y_a_post * g_db.m_He4_u;
    double den_m = num_m + Y_H_post * g_db.m_H1_u + (((mn - mp) <= me) ? (Y_n * g_db.m_H1_u) : 0.0);
    double Yp_CMB = (den_m > 0.0) ? (num_m / den_m) : 0.0;
    double DH = (Y_H_post > 1e-30) ? (Y_d / Y_H_post) : 0.0;
    double He3H = (Y_H_post > 1e-30) ? ((Y_t + Y_He3) / Y_H_post) : 0.0;
    double Li7_only = (Y_H_post > 1e-30) ? (Y_Li7 / Y_H_post) : 0.0;
    double Be7_only = (Y_H_post > 1e-30) ? (Y_Be7 / Y_H_post) : 0.0;
    double Li7H = Li7_only + Be7_only;
    double Li6H = (Y_H_post > 1e-30) ? (Y_Li6_post / Y_H_post) : 0.0;

    double sum_A = 0.0;
    for (int s = 0; s < N_SPEC; ++s) sum_A += g_db.sp_A[s] * Y[s];

    out_summary[0] = Yp_CMB;
    out_summary[1] = Yp_BBN;
    out_summary[2] = DH;
    out_summary[3] = He3H;
    out_summary[4] = Li7H;
    out_summary[5] = Li7_only;
    out_summary[6] = Be7_only;
    out_summary[7] = Li6H;
    out_summary[8] = eta10;
    out_summary[9] = tsol.Neff_final;
    out_summary[10] = Y_n;
    out_summary[11] = Y_p;
    out_summary[12] = sum_A - 1.0;
    out_summary[13] = t;
    out_summary[14] = (double)steps;
    out_summary[15] = (double)n_traj;
    return 0;
}

/* Exposed diagnostic getter for Stage 1 thermodynamics curve */
int bbn_get_thermo_curve(double DeltaNeff, double xi_nu, double G_ratio, double alpha_ratio,
                         double nu_cool_frac, int decoupled,
                         double *Tg_out, double *Tnue_out, double *Tnumu_out,
                         double *t_out, double *a_out, double *Neff_out) {
    ThermoSol tsol;
    if (solve_thermo(DeltaNeff, xi_nu, g_db.GN0 * G_ratio, g_db.alphaem0 * alpha_ratio,
                     g_db.me0, g_db.GF0, nu_cool_frac, decoupled, &tsol) != 0) return -1;
    memcpy(Tg_out, tsol.Tg, tsol.n_pts * sizeof(double));
    memcpy(Tnue_out, tsol.Tnue, tsol.n_pts * sizeof(double));
    memcpy(Tnumu_out, tsol.Tnumu, tsol.n_pts * sizeof(double));
    memcpy(t_out, tsol.t, tsol.n_pts * sizeof(double));
    memcpy(a_out, tsol.a, tsol.n_pts * sizeof(double));
    *Neff_out = tsol.Neff_final;
    return tsol.n_pts;
}
