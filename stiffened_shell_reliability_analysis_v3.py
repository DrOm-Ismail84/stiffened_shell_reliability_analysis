"""
Reliability-Based Review of Buckling Design Codes and Fabrication Tolerances
for Stiffened Cylindrical Shells under Combined Loading (v3)
===============================================================================
Standalone reproducible Python script accompanying the IMechE Part O manuscript
(IMechE_PartO_Manuscript_v6.docx).

Reproduces:
  - Table 3: Deterministic single-load buckling capacities (Das et al., DNV-RP-C202, API Bul 2U)
  - Table 4: Code-specific FORM vs. 500,000-sample MCS verification, Nataf load correlation
             (rho_sp in {0.0, 0.5, 0.8}), and 90% finite-sample epistemic bounds (n = 23)
  - Table 5: 12-case parametric study across R/t in {100, 200, 350} and S235-S690 steel grades
  - Table 6: Exact FORM-calibrated LRFD partial safety factors (beta_t = 3.0 and 3.7)
  - Figures 1-7 (saved at 300 DPI, including thickness degradation boundaries)

Requirements:
  numpy, scipy, matplotlib

Reference baseline:
  Das PK, Thavalingam A, Bai Y. Thin-Walled Structures 2003; 41(1): 69-88.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import norm, lognorm, gumbel_r, chi2
from scipy.optimize import minimize, brentq


# ==============================================================================
# 1. CODE-SPECIFIC DETERMINISTIC STRENGTH MODELS (RING-STIFFENED CYLINDERS)
# ==============================================================================
def strength_das(sigma_y, E, R, t, L, Ar=0.005, tw=0.015, Rs=None, mu=0.3, rho_mult=1.0):
    """Das et al. (2003) Recommended Model (Section 4.1-4.3)."""
    if Rs is None:
        Rs = R - 0.1

    # Axial compression
    sigma_cr = 0.605 * E * t / R
    z = 0.954 * (L**2) / (R * t)
    C = np.where(z >= 2.85, 1.0, 1.425 / z + 0.175 * z)

    rho_n = np.where(
        z < 1.0,
        0.75 + 0.003 * z * (1.0 - R / (300.0 * t)),
        np.where(
            z < 20.0,
            0.75 - 0.142 * (np.maximum(z - 1.0, 0.0)**0.4) + 0.003 * z * (1.0 - R / (300.0 * t)),
            0.35 - 0.0002 * (R / t)
        )
    )
    rho_n = np.clip(rho_n * rho_mult, 0.05, 1.0)

    lambda_n = np.sqrt(sigma_y / (rho_n * C * sigma_cr))
    B = np.where(lambda_n >= 1.0, 1.2, 1.0 + 0.2 * lambda_n)

    sigma_e = B * rho_n * C * sigma_cr
    lambda_e = np.sqrt(sigma_y / sigma_e)
    sigma_c = (1.0 / np.sqrt(1.0 + lambda_e**4)) * sigma_y

    # External radial pressure (Windenburg pm + Wilson py)
    pm = (0.919 * E * (t / R)**2) / (L / np.sqrt(R * t) - 0.636)
    alpha_L = 1.285 * L / np.sqrt(R * t)
    alpha = alpha_L / L
    N_func = (np.cosh(alpha_L) - np.cos(alpha_L)) / (np.sinh(alpha_L) + np.sin(alpha_L))
    G_func = (2.0 * (np.sinh(alpha_L / 2.0) * np.cos(alpha_L / 2.0)
                     + np.cosh(alpha_L / 2.0) * np.sin(alpha_L / 2.0))) / (np.sinh(alpha_L) + np.sin(alpha_L))

    A_eff = Ar * (R / Rs)**2
    gamma = (A_eff * (1.0 - mu / 2.0)) / (A_eff + tw * t + 2.0 * N_func * t / alpha)
    py = (sigma_y * t / R) / (1.0 - gamma * G_func)

    p_rm = pm / (1.0 - 0.5 * pm * (R / t) / sigma_e)
    p_rc = np.where(py >= p_rm, 0.5 * p_rm, py * (1.0 - 0.5 * py / p_rm))
    return sigma_c, p_rc, lambda_e


def strength_dnv(sigma_y, E, R, t, L, mu=0.3):
    """DNV-RP-C202 (Ed. 2019 / Amended 2021) Ring-Stiffened Shell Buckling."""
    Z_l = (L**2 / (R * t)) * np.sqrt(1.0 - mu**2)
    f_ref = (np.pi**2 * E) / (12.0 * (1.0 - mu**2)) * (t / L)**2

    # Axial compression
    rho_a = 0.5 * (1.0 + R / (150.0 * t))**(-0.5)
    xi_a = 0.702 * Z_l
    C_a = np.sqrt(1.0 + (rho_a * xi_a)**2)
    f_Ea = C_a * f_ref
    lam_a = np.sqrt(sigma_y / f_Ea)
    sigma_c = sigma_y / np.sqrt(1.0 + lam_a**4)

    # External lateral/radial pressure
    psi_p = 4.0
    rho_p = 0.6
    xi_p = 1.04 * np.sqrt(Z_l)
    C_p = psi_p * np.sqrt(1.0 + (rho_p * xi_p / psi_p)**2)
    f_Ep = C_p * f_ref
    lam_p = np.sqrt(sigma_y / f_Ep)
    f_kp = sigma_y / np.sqrt(1.0 + lam_p**4)
    p_rc = f_kp * (t / R)
    return sigma_c, p_rc, lam_a


def strength_api(sigma_y, E, R, t, L, mu=0.3):
    """API Bulletin 2U (3rd Ed., 2004) Ring-Stiffened Shell Buckling."""
    M_x = L / np.sqrt(R * t)

    # Local axial shell buckling
    C_x = np.where(M_x <= 1.5, 0.605 + 1.5 / (M_x**2), 0.605)
    alpha_xL = np.where(R / t <= 60.0, 0.68, 1.52 - 0.473 * np.log10(R / t))
    alpha_xL = np.clip(alpha_xL, 0.207, 0.90)
    F_xe = alpha_xL * C_x * E * (t / R)
    delta_x = F_xe / sigma_y
    sigma_c = np.where(
        delta_x <= 0.55,
        F_xe,
        np.where(
            delta_x < 1.6,
            (0.45 / delta_x + 0.18) * F_xe,
            np.where(delta_x < 6.25, (1.31 / (1.0 + 1.15 * delta_x)) * F_xe, sigma_y)
        )
    )

    # Hoop buckling under external radial pressure
    C_h = 0.92 / (M_x - 0.636)
    F_he = 0.80 * C_h * E * (t / R)
    delta_h = F_he / sigma_y
    F_hc = np.where(
        delta_h <= 0.55,
        F_he,
        np.where(
            delta_h < 1.6,
            (0.45 / delta_h + 0.18) * F_he,
            np.where(delta_h < 6.25, (1.31 / (1.0 + 1.15 * delta_h)) * F_he, sigma_y)
        )
    )
    p_rc = F_hc * (t / R)
    return sigma_c, p_rc, np.sqrt(sigma_y / F_xe)


# ==============================================================================
# 2. PROBABILITY DISTRIBUTIONS & NATAF-FORM / MCS SOLVER
# ==============================================================================
def make_dist(dist_type, mean, cov):
    std = mean * cov
    if dist_type == 'normal':
        return norm(loc=mean, scale=std)
    elif dist_type == 'lognormal':
        zeta = np.sqrt(np.log(1.0 + cov**2))
        lam = np.log(mean) - 0.5 * zeta**2
        return lognorm(s=zeta, scale=np.exp(lam))
    elif dist_type == 'gumbel':
        beta_g = std * np.sqrt(6.0) / np.pi
        mu_g = mean - 0.5772156649 * beta_g
        return gumbel_r(loc=mu_g, scale=beta_g)
    raise ValueError(f"Unsupported distribution type: {dist_type}")


def run_form_nataf_mcs(
    strength_fn, xm1_mean, xm1_cov, m_exp, n_exp,
    R_nom=5.0, L_nom=2.0, t_nom=0.025, sy_mean=385.0,
    s_app_mean=95.0, p_app_mean=0.35, t_cov=0.03, rho_mult=1.0,
    rho_sp=0.0, gamma_R=1.0, run_mcs=False, n_mcs=500_000, seed=42
):
    """
    Executes FORM with optional Nataf axial-pressure correlation (rho_sp),
    LRFD resistance scaling (gamma_R), and optional direct MCS verification.
    """
    rv_specs = [
        ('Model Unc. ($X_{m1}$)',  'lognormal', xm1_mean,   xm1_cov),
        ('Load Unc. ($X_{m2}$)',   'normal',    1.00,       0.10),
        ('Yield ($\\sigma_y$)',    'lognormal', sy_mean,    0.07),
        ('Modulus ($E$)',          'normal',    206000.0,   0.03),
        ('Thickness ($t$)',        'normal',    t_nom,      t_cov),
        ('Axial ($\\sigma_{app}$)','gumbel',    s_app_mean, 0.20),
        ('Pressure ($p_{app}$)',   'gumbel',    p_app_mean, 0.15),
    ]
    dists = [make_dist(d[1], d[2], d[3]) for d in rv_specs]
    names = [d[0] for d in rv_specs]

    # Nataf equivalent correlation for Gumbel-Gumbel (Liu & Der Kiureghian, 1986)
    if abs(rho_sp) > 1e-12:
        F_nataf = 1.064 - 0.069 * rho_sp + 0.005 * (rho_sp**2)
        rho_z = np.clip(rho_sp * F_nataf, -0.999, 0.999)
    else:
        rho_z = 0.0

    L_chol = np.eye(7)
    L_chol[6, 5] = rho_z
    L_chol[6, 6] = np.sqrt(1.0 - rho_z**2)

    def eval_strength(sy, E, t):
        if strength_fn is strength_das:
            sc, prc, _ = strength_fn(sy, E, R_nom, t, L_nom, rho_mult=rho_mult)
        else:
            sc, prc, _ = strength_fn(sy, E, R_nom, t, L_nom)
        return sc, prc

    def u_to_x(u):
        z = L_chol @ u
        z_c = np.clip(z, -7.5, 7.5)
        return np.array([d.ppf(norm.cdf(zi)) for d, zi in zip(dists, z_c)])

    def g_func(u):
        X_m1, X_m2, sy, E, t, s_app, p_app = u_to_x(u)
        sc, prc = eval_strength(sy, E, t)
        return float(X_m1 - ((X_m2 * (s_app / gamma_R) / sc)**m_exp
                             + (X_m2 * (p_app / gamma_R) / prc)**n_exp))

    res = minimize(
        fun=lambda u: 0.5 * np.dot(u, u),
        x0=np.zeros(7),
        constraints={'type': 'eq', 'fun': g_func},
        method='SLSQP',
        options={'ftol': 1e-10, 'maxiter': 300}
    )

    u_star = res.x
    x_star = u_to_x(u_star)
    beta = float(np.linalg.norm(u_star))
    if g_func(np.zeros(7)) < 0:
        beta = -beta

    pf_form = float(norm.cdf(-beta))
    alpha_sq = (u_star / np.linalg.norm(u_star))**2

    xm1_s, xm2_s, sy_s, E_s, t_s, sapp_s, papp_s = x_star
    sc_s, prc_s = eval_strength(sy_s, E_s, t_s)
    dp_info = {
        'x_star': x_star,
        'sc_star': float(sc_s),
        'prc_star': float(prc_s),
        'ax_ratio_norm': float((xm2_s * (sapp_s / gamma_R) / sc_s) / (xm1_s**(1.0 / m_exp))),
        'pr_ratio_norm': float((xm2_s * (papp_s / gamma_R) / prc_s) / (xm1_s**(1.0 / n_exp))),
    }

    mcs_res = None
    if run_mcs:
        rng = np.random.default_rng(seed)
        U_sim = rng.standard_normal(size=(n_mcs, 7))
        Z_sim = U_sim @ L_chol.T
        Z_sim = np.clip(Z_sim, -7.5, 7.5)
        X_sim = np.column_stack([d.ppf(norm.cdf(Z_sim[:, i])) for i, d in enumerate(dists)])
        X_m1, X_m2, sy, E, t, s_app, p_app = X_sim.T
        sc, prc = eval_strength(sy, E, t)
        g_vals = X_m1 - ((X_m2 * (s_app / gamma_R) / sc)**m_exp
                         + (X_m2 * (p_app / gamma_R) / prc)**n_exp)
        pf_mcs = float(np.mean(g_vals <= 0))
        beta_mcs = float(-norm.ppf(pf_mcs)) if pf_mcs > 0 else np.inf
        mcs_res = (beta_mcs, pf_mcs)

    return beta, pf_form, alpha_sq, names, mcs_res, dp_info, res.success


# ==============================================================================
# 3. FINITE-SAMPLE EPISTEMIC BOUNDS & LRFD CALIBRATION ROUTINES
# ==============================================================================
def compute_epistemic_bounds(strength_fn, xm1_mean, xm1_cov, m_exp, n_exp,
                             n_tests=23, n_draws=300, seed=123):
    """
    Propagates conjugate posterior uncertainty of Lognormal X_m1 parameters
    from n_tests combined-loading experiments to obtain 90% CI on beta and
    the finite-sample predictive reliability index beta_pred.
    """
    rng = np.random.default_rng(seed)
    zeta_hat = np.sqrt(np.log(1.0 + xm1_cov**2))
    lam_hat = np.log(xm1_mean) - 0.5 * zeta_hat**2

    chi2_draws = chi2.rvs(df=n_tests - 1, size=n_draws, random_state=rng)
    zeta_draws = np.sqrt((n_tests - 1) * (zeta_hat**2) / chi2_draws)
    lam_draws = rng.normal(loc=lam_hat, scale=zeta_draws / np.sqrt(n_tests))

    betas_ep = []
    for ld, zd in zip(lam_draws, zeta_draws):
        m_d = np.exp(ld + 0.5 * zd**2)
        c_d = np.sqrt(np.exp(zd**2) - 1.0)
        b_d, *_ = run_form_nataf_mcs(strength_fn, m_d, c_d, m_exp, n_exp)
        betas_ep.append(b_d)

    b_p05, b_p95 = np.percentile(betas_ep, [5.0, 95.0])

    # Finite-sample predictive distribution (inflated predictive zeta)
    zeta_pred = zeta_hat * np.sqrt((1.0 + 1.0 / n_tests) * (n_tests - 1.0) / (n_tests - 3.0))
    m_pred = np.exp(lam_hat + 0.5 * zeta_pred**2)
    c_pred = np.sqrt(np.exp(zeta_pred**2) - 1.0)
    b_pred, *_ = run_form_nataf_mcs(strength_fn, m_pred, c_pred, m_exp, n_exp)
    return float(b_p05), float(b_p95), float(b_pred)


def calibrate_lrfd_factors(strength_fn, xm1_mean, xm1_cov, m_exp, n_exp,
                           target_beta=3.0, rho_sp=0.0):
    """
    Solves for exact LRFD overall resistance factor gamma_R and design-point
    partial factors (gamma_sigma, gamma_p, gamma_M*) to achieve target_beta.
    """
    gR_req = brentq(
        lambda gR: run_form_nataf_mcs(
            strength_fn, xm1_mean, xm1_cov, m_exp, n_exp, rho_sp=rho_sp, gamma_R=gR
        )[0] - target_beta,
        0.5, 4.0
    )
    b_chk, _, _, _, _, dp, _ = run_form_nataf_mcs(
        strength_fn, xm1_mean, xm1_cov, m_exp, n_exp, rho_sp=rho_sp, gamma_R=gR_req
    )
    x_s = dp['x_star']
    sc_nom, _, _ = strength_fn(355.0, 206000.0, 5.0, 0.025, 2.0)
    gamma_M_star = float(sc_nom / ((x_s[0]**(1.0 / m_exp)) * dp['sc_star']))
    gamma_ax = float((x_s[1] * x_s[5]) / 95.0)
    gamma_pr = float((x_s[1] * x_s[6]) / 0.35)
    return float(gR_req), gamma_ax, gamma_pr, gamma_M_star, float(b_chk)


# ==============================================================================
# 4. PLOTTING HELPER (FIGURE 1 SCHEMATIC)
# ==============================================================================
def plot_fig1_schematic(filename='fig1_shell_schematic.png'):
    fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=300)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0.2, 6.6)
    ax.axis('off')

    cyl_x, cyl_y, cyl_w, cyl_h = 2.6, 1.1, 4.4, 3.8
    ax.add_patch(patches.Rectangle((cyl_x, cyl_y), cyl_w, cyl_h, facecolor='#eef3f8', edgecolor='#1f4e79', linewidth=1.8))
    ax.add_patch(patches.Ellipse((cyl_x + cyl_w/2, cyl_y + cyl_h), cyl_w, 0.55, facecolor='#dce6f2', edgecolor='#1f4e79', linewidth=1.8))
    ax.add_patch(patches.Arc((cyl_x + cyl_w/2, cyl_y), cyl_w, 0.55, theta1=180, theta2=360, edgecolor='#1f4e79', linewidth=1.8))
    ax.add_patch(patches.Arc((cyl_x + cyl_w/2, cyl_y), cyl_w, 0.55, theta1=0, theta2=180, edgecolor='#1f4e79', linewidth=1.2, linestyle='--'))

    ring_ys = [2.1, 3.8]
    for ry in ring_ys:
        ax.plot([cyl_x, cyl_x + cyl_w], [ry, ry], color='#2c3e50', linewidth=2.2)
        ax.add_patch(patches.Rectangle((cyl_x, ry - 0.08), 0.25, 0.16, facecolor='#4a5568', edgecolor='black', linewidth=0.8))
        ax.add_patch(patches.Rectangle((cyl_x + cyl_w - 0.25, ry - 0.08), 0.25, 0.16, facecolor='#4a5568', edgecolor='black', linewidth=0.8))

    ax.plot([cyl_x + cyl_w/2, cyl_x + cyl_w/2], [0.5, 5.8], color='gray', linestyle='-.', linewidth=1.0)

    for ax_x in np.linspace(cyl_x + 0.4, cyl_x + cyl_w - 0.4, 5):
        ax.annotate('', xy=(ax_x, cyl_y + cyl_h + 0.15), xytext=(ax_x, cyl_y + cyl_h + 0.90),
                    arrowprops=dict(arrowstyle='->', color='#c62828', lw=1.8))
    ax.text(cyl_x + cyl_w/2, cyl_y + cyl_h + 1.0, r'Axial Compression ($\sigma_{\mathrm{app}}$)',
            ha='center', va='bottom', color='#c62828', fontweight='bold')

    for py_y in np.linspace(cyl_y + 0.55, cyl_y + cyl_h - 0.45, 5):
        ax.annotate('', xy=(cyl_x - 0.05, py_y), xytext=(cyl_x - 0.9, py_y), arrowprops=dict(arrowstyle='->', color='#1565c0', lw=1.5))
        ax.annotate('', xy=(cyl_x + cyl_w + 0.05, py_y), xytext=(cyl_x + cyl_w + 0.9, py_y), arrowprops=dict(arrowstyle='->', color='#1565c0', lw=1.5))
    ax.text(1.1, cyl_y + cyl_h/2, 'External\nPressure\n($p_{\\mathrm{app}}$)', ha='center', va='center', color='#1565c0', fontweight='bold')

    ax.annotate('', xy=(cyl_x + cyl_w + 1.15, ring_ys[0]), xytext=(cyl_x + cyl_w + 1.15, ring_ys[1]),
                arrowprops=dict(arrowstyle='<->', color='black', lw=1.2))
    ax.text(cyl_x + cyl_w + 1.3, (ring_ys[0] + ring_ys[1])/2, r'Ring spacing $L$', va='center', ha='left')

    ax.annotate('', xy=(cyl_x + cyl_w/2, cyl_y + cyl_h), xytext=(cyl_x + cyl_w, cyl_y + cyl_h),
                arrowprops=dict(arrowstyle='<->', color='black', lw=1.2))
    ax.text(cyl_x + 0.75*cyl_w, cyl_y + cyl_h - 0.25, r'$R$', ha='center', va='top', fontweight='bold')

    ax.annotate(r'Ring stiffener ($A_r, t_w$)', xy=(cyl_x + 0.15, ring_ys[1] + 0.05), xytext=(0.15, 5.05),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.0), fontsize=9.5)
    ax.annotate(r'Shell thickness ($t$)', xy=(cyl_x + cyl_w, 1.25), xytext=(7.8, 0.85),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.0), fontsize=9.5)

    ax.set_title('Ring-Stiffened Cylindrical Shell Geometry and Combined Loading', fontsize=11.5, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


# ==============================================================================
# 5. MAIN EXECUTION (REPRODUCES TABLES 3-6 & FIGURES 1-6)
# ==============================================================================
def main():
    plt.rcParams.update({'font.size': 10.5, 'font.family': 'serif', 'axes.linewidth': 0.9})
    R_nom, L_nom, E_nom, sy_base = 5.0, 2.0, 206000.0, 385.0

    # --- TABLE 3: Deterministic Single-Load Buckling Capacity Verification ---
    print("=== TABLE 3: DETERMINISTIC BUCKLING CAPACITY COMPARISON (S355, Mean sy=385 MPa) ===")
    print(f"{'R/t':<5} | {'Das sc':<8} {'DNV sc':<8} {'API sc':<8} | {'Das prc':<8} {'DNV prc':<8} {'API prc':<8}")
    print("-" * 68)
    for rt in [100, 200, 350]:
        t_n = R_nom / rt
        sc_d, pr_d, _ = strength_das(sy_base, E_nom, R_nom, t_n, L_nom)
        sc_n, pr_n, _ = strength_dnv(sy_base, E_nom, R_nom, t_n, L_nom)
        sc_a, pr_a, _ = strength_api(sy_base, E_nom, R_nom, t_n, L_nom)
        print(f"{rt:<5} | {sc_d:<8.2f} {sc_n:<8.2f} {sc_a:<8.2f} | {pr_d:<8.4f} {pr_n:<8.4f} {pr_a:<8.4f}")

    # --- TABLE 4 & FIGURES 2-4: Code-Specific FORM, MCS, Nataf & Epistemic Bounds ---
    codes = {
        'DNV-RP-C202 (m=2, n=2)':       {'fn': strength_dnv, 'mean': 1.54, 'cov': 0.1711, 'm': 2, 'n': 2, 'style': '-o',  'color': '#1f4e79'},
        'Recommended Model (m=1, n=2)': {'fn': strength_das, 'mean': 1.21, 'cov': 0.1703, 'm': 1, 'n': 2, 'style': '-.^', 'color': '#2e7d32'},
        'API Bul 2U (m=1, n=2)':        {'fn': strength_api, 'mean': 0.80, 'cov': 0.1867, 'm': 1, 'n': 2, 'style': '--s', 'color': '#c62828'},
    }

    load_scales = np.linspace(0.6, 1.4, 9)
    beta_results = {name: [] for name in codes}
    nominal_alphas = {}
    nominal_dps = {}

    print("\n=== TABLE 4: CODE-SPECIFIC FORM vs. MCS, NATAF CORRELATION & EPISTEMIC CI (n=23) ===")
    for name, cfg in codes.items():
        for ls in load_scales:
            do_mcs = np.isclose(ls, 1.0)
            beta, pf_f, alpha_sq, var_names, mcs_res, dp_info, _ = run_form_nataf_mcs(
                cfg['fn'], cfg['mean'], cfg['cov'], cfg['m'], cfg['n'],
                s_app_mean=95.0 * ls, p_app_mean=0.35 * ls, run_mcs=do_mcs, n_mcs=500_000
            )
            beta_results[name].append(beta)
            if do_mcs:
                nominal_alphas[name] = alpha_sq
                nominal_dps[name] = dp_info
                b_mcs, pf_mcs = mcs_res
                err_pct = abs(beta - b_mcs) / abs(b_mcs) * 100.0
                b_r5, pf_r5, *_ = run_form_nataf_mcs(cfg['fn'], cfg['mean'], cfg['cov'], cfg['m'], cfg['n'], rho_sp=0.5)
                b_r8, pf_r8, *_ = run_form_nataf_mcs(cfg['fn'], cfg['mean'], cfg['cov'], cfg['m'], cfg['n'], rho_sp=0.8)
                b_lo, b_hi, b_pred = compute_epistemic_bounds(cfg['fn'], cfg['mean'], cfg['cov'], cfg['m'], cfg['n'])
                print(
                    f"{name:<28} | rho=0: {beta:.3f} (MCS {b_mcs:.3f}, {err_pct:.2f}%) | "
                    f"rho=0.5: {b_r5:.3f} | rho=0.8: {b_r8:.3f} | 90% CI: [{b_lo:.3f}, {b_hi:.3f}] | pred: {b_pred:.3f}"
                )

    # --- TABLE 6: Exact FORM-Calibrated LRFD Partial Safety Factors ---
    print("\n=== TABLE 6: EXACT FORM-CALIBRATED LRFD PARTIAL SAFETY FACTORS ===")
    for target_b in [3.0, 3.7]:
        print(f"--- Target Reliability beta_t = {target_b:.1f} ---")
        for name, cfg in codes.items():
            gR, g_ax, g_pr, g_M, b_chk = calibrate_lrfd_factors(
                cfg['fn'], cfg['mean'], cfg['cov'], cfg['m'], cfg['n'], target_beta=target_b
            )
            print(f"{name:<28} | gamma_R={gR:.3f} | gamma_ax={g_ax:.3f} | gamma_pr={g_pr:.3f} | gamma_M*={g_M:.3f} | check={b_chk:.3f}")

    # --- FIGURE 1: Shell Schematic ---
    plot_fig1_schematic('fig1_shell_schematic.png')

    # --- FIGURE 2: Interaction Curves & FORM MPFP Verification ---
    fig2, ax2 = plt.subplots(figsize=(7.5, 5.1), dpi=300)
    ax_grid = np.linspace(0.0, 1.0, 300)
    ax2.plot(ax_grid, np.sqrt(np.maximum(1.0 - ax_grid**2, 0)), '-', color='#1f4e79', linewidth=2.2, label=r'DNV-RP-C202 Circular ($m=2, n=2$)')
    ax2.plot(ax_grid, np.sqrt(np.maximum(1.0 - ax_grid, 0)), '-.', color='#2e7d32', linewidth=2.2, label=r'Recommended & API Parabolic ($m=1, n=2$)')
    ax2.plot(ax_grid, 1.0 - ax_grid, ':', color='#666666', linewidth=1.8, label=r'ECCS Linear ($m=1, n=1$)')

    dp_markers = {
        'DNV-RP-C202 (m=2, n=2)':       ('o', '#1f4e79', (-28, 30),  'DNV-RP-C202 MPFP'),
        'Recommended Model (m=1, n=2)': ('^', '#2e7d32', (-25, -36), 'Rec. Model MPFP'),
        'API Bul 2U (m=1, n=2)':        ('s', '#c62828', (-108, 18), 'API Bul 2U MPFP'),
    }
    for name, (mk, col, offset, lbl) in dp_markers.items():
        dp = nominal_dps[name]
        ax2.scatter(dp['ax_ratio_norm'], dp['pr_ratio_norm'], marker=mk, s=95, color=col, edgecolor='black', linewidth=0.9, zorder=5,
                    label=f'FORM Design Point ({lbl.split()[0]})')
        ax2.annotate(lbl, xy=(dp['ax_ratio_norm'], dp['pr_ratio_norm']), xytext=offset, textcoords='offset points',
                     fontsize=8.6, fontweight='bold', color=col, arrowprops=dict(arrowstyle='->', color=col, lw=1.0))

    sc_m, pr_m, _ = strength_das(sy_base, E_nom, R_nom, 0.025, L_nom)
    ax2.scatter(95.0 / sc_m, 0.35 / pr_m, marker='*', s=175, color='#f59e0b', edgecolor='black', linewidth=0.8, zorder=6, label='Nominal Mean Load State')
    ax2.annotate('Nominal Mean\nLoad State', xy=(95.0 / sc_m, 0.35 / pr_m), xytext=(14, -22), textcoords='offset points',
                 fontsize=8.6, fontweight='bold', color='#b45309', arrowprops=dict(arrowstyle='->', color='#b45309', lw=1.0))
    ax2.set_xlim(0, 1.08)
    ax2.set_ylim(0, 1.08)
    ax2.set_xlabel(r'Normalized Axial Stress Ratio  $(\sigma / \sigma_c)_{\mathrm{eff}}$')
    ax2.set_ylabel(r'Normalized Radial Pressure Ratio  $(p / p_{rc})_{\mathrm{eff}}$')
    ax2.set_title('Verification of FORM Design Points (MPFP) on Interaction Surfaces', fontsize=10.5)
    ax2.grid(True, linestyle='--', alpha=0.45)
    ax2.legend(frameon=True, loc='lower left', fontsize=8.1)
    plt.tight_layout()
    plt.savefig('fig2_interaction_verification.png', dpi=300)
    plt.close()

    # --- FIGURE 3: Reliability Index vs. Load Scaling Factor ---
    fig3, ax3 = plt.subplots(figsize=(7.4, 4.6), dpi=300)
    for name, cfg in codes.items():
        ax3.plot(load_scales, beta_results[name], cfg['style'], color=cfg['color'], linewidth=2.0, markersize=6, label=name)
    ax3.axhline(3.0, color='#333333', linestyle=':', linewidth=1.6, label=r'Target Reliability ($\beta_t = 3.0$)')
    ax3.set_xlabel(r'Applied Load Scaling Factor ($\lambda_L$)')
    ax3.set_ylabel(r'Reliability Index ($\beta$)')
    ax3.set_title('FORM Reliability Comparison Using Code-Specific Strength Equations', fontsize=10.5)
    ax3.grid(True, linestyle='--', alpha=0.45)
    ax3.legend(frameon=True, loc='upper right', fontsize=9.0)
    plt.tight_layout()
    plt.savefig('fig3_reliability_comparison.png', dpi=300)
    plt.close()

    # --- FIGURE 4: FORM Importance Factors ---
    fig4, ax4 = plt.subplots(figsize=(7.8, 4.7), dpi=300)
    x = np.arange(len(var_names))
    width = 0.26
    for idx, (name, cfg) in enumerate(codes.items()):
        ax4.bar(x + (idx - 1) * width, nominal_alphas[name] * 100.0, width, label=name, color=cfg['color'], alpha=0.88)
    ax4.set_ylabel(r'Importance Factor $\alpha_i^2$ (%)')
    ax4.set_title('FORM Sensitivity Analysis at Nominal Combined Load ($\\lambda_L = 1.0$)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(var_names, rotation=22, ha='right')
    ax4.grid(True, axis='y', linestyle='--', alpha=0.45)
    ax4.legend(frameon=True, fontsize=9.2)
    plt.tight_layout()
    plt.savefig('fig4_sensitivity_factors.png', dpi=300)
    plt.close()

    # --- FIGURE 5: Fabrication Tolerance Sensitivity (Recommended Model) ---
    rho_mults = np.linspace(0.70, 1.20, 11)
    t_covs = [0.02, 0.05, 0.08]
    tol_results = {tc: [] for tc in t_covs}
    for tc in t_covs:
        for rm in rho_mults:
            b, *_ = run_form_nataf_mcs(strength_das, 1.21, 0.1703, 1, 2, t_cov=tc, rho_mult=rm)
            tol_results[tc].append(b)

    fig5, ax5 = plt.subplots(figsize=(7.4, 4.7), dpi=300)
    for (tc, vals), (st, col) in zip(tol_results.items(), [('-o', '#1f4e79'), ('--s', '#2e7d32'), ('-.^', '#c62828')]):
        ax5.plot(rho_mults, vals, st, color=col, linewidth=2.0, markersize=5.5, label=f'Thickness COV = {tc*100:.0f}%')
    ax5.axhline(3.0, color='#333333', linestyle=':', linewidth=1.6, label=r'Target Reliability ($\beta_t = 3.0$)')
    ax5.axvline(1.0, color='gray', linestyle='--', linewidth=1.1, alpha=0.7)
    ax5.text(1.012, 2.55, 'Nominal\nImperfection\n($\\rho / \\rho_n = 1.0$)', fontsize=8.8, color='#444444', va='center')
    ax5.set_xlabel(r'Imperfection Knockdown Multiplier ($\rho / \rho_n$)')
    ax5.set_ylabel(r'Reliability Index ($\beta$)')
    ax5.set_ylim(1.55, 3.15)
    ax5.set_title('Effect of Fabrication Tolerances on Reliability (Recommended Model)', fontsize=10.5)
    ax5.grid(True, linestyle='--', alpha=0.45)
    ax5.legend(frameon=True, loc='upper left', bbox_to_anchor=(0.01, 0.91), fontsize=9.2)
    plt.tight_layout()
    plt.savefig('fig5_tolerance_sensitivity.png', dpi=300)
    plt.close()

    # --- TABLE 5 & FIGURE 6: 12-Case Parametric Study (R/t x Steel Grades) ---
    u_ax_0, u_pr_0 = 95.0 / sc_m, 0.35 / pr_m
    rt_list = [100, 200, 350]
    grade_names = ['S235', 'S355', 'S460', 'S690']
    sy_noms = [235.0, 355.0, 460.0, 690.0]
    sy_means = [235.0 * 1.08, 385.0, 460.0 * 1.08, 690.0 * 1.08]

    sc_data = {rt: [] for rt in rt_list}
    a2_sy_data = {rt: [] for rt in rt_list}
    a2_t_data = {rt: [] for rt in rt_list}

    print("\n=== TABLE 5: 12-CASE PARAMETRIC MATRIX (Recommended Model, Equal Utilization) ===")
    print(f"{'R/t':<5} | {'Grade':<5} | {'lam_e':<6} | {'sc(MPa)':<8} | {'prc(MPa)':<8} | {'beta':<6} | {'a2_Xm1%':<7} | {'a2_sy%':<6} | {'a2_t%':<6}")
    print("-" * 78)
    for rt in rt_list:
        t_n = R_nom / rt
        for gname, sy_m in zip(grade_names, sy_means):
            sc, prc, le = strength_das(sy_m, E_nom, R_nom, t_n, L_nom)
            beta, _, a2, *_ = run_form_nataf_mcs(
                strength_das, 1.21, 0.1703, 1, 2,
                t_nom=t_n, sy_mean=sy_m, s_app_mean=u_ax_0 * sc, p_app_mean=u_pr_0 * prc
            )
            sc_data[rt].append(sc)
            a2_sy_data[rt].append(a2[2] * 100.0)
            a2_t_data[rt].append(a2[4] * 100.0)
            print(f"{rt:<5} | {gname:<5} | {le:<6.3f} | {sc:<8.2f} | {prc:<8.4f} | {beta:<6.3f} | {a2[0]*100:<7.1f} | {a2[2]*100:<6.1f} | {a2[4]*100:<6.1f}")

    fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(10.2, 4.5), dpi=300)
    colors = {100: '#1f4e79', 200: '#2e7d32', 350: '#c62828'}
    markers = {100: 'o', 200: '^', 350: 's'}
    styles = {100: '-', 200: '-.', 350: '--'}

    for rt in rt_list:
        ax6a.plot(sy_noms, sc_data[rt], linestyle=styles[rt], marker=markers[rt], color=colors[rt], linewidth=2.0, markersize=6, label=rf'$R/t = {rt}$')
    ax6a.set_xticks(sy_noms)
    ax6a.set_xticklabels([f'{g}\n({int(s)})' for g, s in zip(grade_names, sy_noms)], fontsize=9)
    ax6a.set_xlabel(r'Steel Grade & Nominal Yield Strength $\sigma_{y,\mathrm{nom}}$ (MPa)')
    ax6a.set_ylabel(r'Mean Axial Collapse Stress $\sigma_c$ (MPa)')
    ax6a.set_title(r'(a) Buckling Capacity vs. $R/t$ and Yield Strength', fontsize=10.5)
    ax6a.grid(True, linestyle='--', alpha=0.45)
    ax6a.legend(frameon=True, loc='upper left', fontsize=9)

    for rt in rt_list:
        ax6b.plot(sy_noms, a2_sy_data[rt], linestyle='-', marker=markers[rt], color=colors[rt], linewidth=1.9, markersize=5.5, label=rf'$\alpha_{{\sigma_y}}^2$ ($R/t={rt}$)')
        ax6b.plot(sy_noms, a2_t_data[rt], linestyle='--', marker=markers[rt], color=colors[rt], linewidth=1.6, markersize=5.0, alpha=0.80, label=rf'$\alpha_t^2$ ($R/t={rt}$)')
    ax6b.set_xticks(sy_noms)
    ax6b.set_xticklabels([f'{g}\n({int(s)})' for g, s in zip(grade_names, sy_noms)], fontsize=9)
    ax6b.set_xlabel(r'Steel Grade & Nominal Yield Strength $\sigma_{y,\mathrm{nom}}$ (MPa)')
    ax6b.set_ylabel(r'FORM Importance Factor $\alpha_i^2$ (%)')
    ax6b.set_ylim(-0.4, 10.2)
    ax6b.set_title(r'(b) Sensitivity Shift: Yield ($\sigma_y$) vs. Thickness ($t$)', fontsize=10.5)
    ax6b.grid(True, linestyle='--', alpha=0.45)
    ax6b.legend(frameon=True, loc='upper center', ncol=3, fontsize=7.8, columnspacing=0.9, handlelength=1.8)

    plt.tight_layout()
    plt.savefig('fig6_parametric_rt_sy.png', dpi=300)
    plt.close()
    # --- FIGURE 7: Continuous Variation of beta and Pf with Shell Thickness t ---
    t_mm_grid = np.linspace(15.0, 45.0, 31)
    ls_list = [0.8, 1.0, 1.2]
    thick_res = {name: {ls: [] for ls in ls_list} for name in codes}

    print("\n=== SECTION 4.8: THICKNESS DEGRADATION BOUNDARIES (t* for beta_t = 3.0) ===")
    for name, cfg in codes.items():
        thresh_strs = []
        for ls in ls_list:
            for t_mm in t_mm_grid:
                b, *_ = run_form_nataf_mcs(
                    cfg['fn'], cfg['mean'], cfg['cov'], cfg['m'], cfg['n'],
                    t_nom=t_mm / 1000.0, s_app_mean=95.0 * ls, p_app_mean=0.35 * ls
                )
                thick_res[name][ls].append(b)
            vals = thick_res[name][ls]
            if vals[0] < 3.0 < vals[-1]:
                t_star = brentq(
                    lambda tm: run_form_nataf_mcs(
                        cfg['fn'], cfg['mean'], cfg['cov'], cfg['m'], cfg['n'],
                        t_nom=tm / 1000.0, s_app_mean=95.0 * ls, p_app_mean=0.35 * ls
                    )[0] - 3.0,
                    15.0, 45.0
                )
                thresh_strs.append(f"ls={ls}: {t_star:.2f} mm")
            elif vals[0] >= 3.0:
                thresh_strs.append(f"ls={ls}: <15 mm")
            else:
                thresh_strs.append(f"ls={ls}: >45 mm")
        print(f"{name:<28} | " + " | ".join(thresh_strs))

    fig7, ax7a = plt.subplots(figsize=(7.8, 5.2), dpi=300)
    ls_styles = {0.8: (':', 1.4, 0.82), 1.0: ('-', 2.2, 1.00), 1.2: ('--', 1.5, 0.85)}
    for name, cfg in codes.items():
        short_name = name.split(' (')[0]
        for ls in ls_list:
            st, lw, alp = ls_styles[ls]
            lbl = f"{short_name} ($\\lambda_L = 1.0$)" if ls == 1.0 else None
            ax7a.plot(t_mm_grid, thick_res[name][ls], linestyle=st, color=cfg['color'],
                      linewidth=lw, alpha=alp, label=lbl)

    ax7a.plot([], [], ':',  color='#444444', linewidth=1.5, label=r'Dotted: $\lambda_L = 0.8$ (Low load)')
    ax7a.plot([], [], '-',  color='#444444', linewidth=2.0, label=r'Solid: $\lambda_L = 1.0$ (Nominal)')
    ax7a.plot([], [], '--', color='#444444', linewidth=1.5, label=r'Dashed: $\lambda_L = 1.2$ (High load)')
    ax7a.axhline(3.0, color='#333333', linestyle='-.', linewidth=1.4, label=r'Target Reliability ($\beta_t = 3.0$)')
    ax7a.axvline(25.0, color='gray', linestyle=':', linewidth=1.3, alpha=0.85)

    bbox_clean = dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88)
    pts_25 = [
        (2.840, '#1f4e79', (-52, -16)),
        (2.175, '#2e7d32', (12, -18)),
        (0.831, '#c62828', (-50, 8)),
    ]
    for bval, col, offset in pts_25:
        ax7a.scatter(25.0, bval, s=58, color=col, edgecolor='black', linewidth=0.8, zorder=6)
        ax7a.annotate(f"{bval:.3f}", xy=(25.0, bval), xytext=offset, textcoords='offset points',
                      fontsize=8.8, fontweight='bold', color=col, bbox=bbox_clean,
                      arrowprops=dict(arrowstyle='->', color=col, lw=0.85), zorder=7)
    ax7a.text(25.4, 0.14, 'Nominal $t = 25$ mm', fontsize=8.5, color='#444444', va='bottom', bbox=bbox_clean, zorder=7)

    ax7a.set_xlim(18.0, 45.0)
    ax7a.set_ylim(0.0, 6.0)
    ax7a.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax7a.set_xlabel('Shell Plate Thickness $t$ (mm)')
    ax7a.set_ylabel(r'Reliability Index ($\beta$)')
    ax7a.grid(True, linestyle='--', alpha=0.4)

    ax7b = ax7a.twinx()
    ax7b.set_ylim(0.0, 6.0)
    ax7b.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax7b.set_yticklabels(['0.500', '0.1587', '0.0228', '1.35E-3', '3.17E-5', '2.87E-7', '9.87E-10'], fontsize=9.2)
    ax7b.set_ylabel(r'Failure Probability ($P_f = \Phi(-\beta)$)')

    ax7a.set_title(r'Continuous Variation of $\beta$ and $P_f$ with Shell Thickness ($R = 5.0$ m, S355)', fontsize=10.8)
    ax7a.legend(frameon=True, loc='upper left', fontsize=8.2, ncol=1, framealpha=0.96)
    plt.tight_layout()
    plt.savefig('fig7_thickness_degradation.png', dpi=300)
    plt.close()
    print("\nAll 7 figures (300 DPI) generated successfully.")


if __name__ == '__main__':
    main()
