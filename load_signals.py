"""Data-center loads in MW, independent of PSS/E."""
import numpy as np
import pandas as pd


def measured_series(path):
    """Return source times in seconds, MW and the sampling assumption."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    col = "total_load_MW" if "total_load_MW" in df else "数据中心总负荷MW"
    y = df[col].to_numpy(dtype=float)
    measured = "timestamp" in df
    t = df.timestamp.to_numpy(dtype=float) if measured else np.arange(len(y)) * 0.1
    if len(t) < 2 or not np.isfinite([t, y]).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected increasing timestamps and finite MW measurements")
    return t - t[0], y, measured


def replay(path, n_steps, dt, n_sites):
    """Split a measured total equally across sites without repeating missing tails."""
    t, y, _ = measured_series(path)
    grid = np.arange(n_steps) * dt
    if grid[-1] > t[-1] + 1e-8:
        raise ValueError("Measured load ends before simulation finishes")
    if np.any(np.diff(t)[t[:-1] < grid[-1]] > 0.5):
        raise ValueError("Gap > 0.5 s in replay window. Select a continuous segment.")
    return np.repeat(np.interp(grid, t, y)[:, None] / n_sites, n_sites, axis=1)


# ============================================================
#  AI 数据中心负荷模型
#  说明：
#   - 三个数据中心母线默认 [4, 20, 21]，额定 200/225/250 MW
#   - 母线 21 为参考站，相位独立演化；其他站每次参考站换相
#     以 p_sync 概率跟随
#   - IT 相位偏移 δ∈[-15%, +25%]，迭代周期 ~10-30 s
#   - IT 叠加零均值 OU 过程，θ=0.05 s^-1 (相关时间 20 s)
#   - HVAC(τ=60s) / chiller(τ=120s) 一阶滞后，aux 准静态慢 OU
#   - 相位持续时间抖动与独立快速 OU 噪声，补足中高频扰动
#   - 输出 P_i(t) = P_IT + P_HVAC + P_chiller + P_aux + P_fast
#   - 返回 ndarray, shape (n_steps, n_sites)，单位 MW
# ============================================================
def generate_ai_datacenter_signal(
        n_steps, dt,
        bus_ids=(4, 20, 21),
        p_rated=(200.0, 225.0, 250.0),
        alpha_it=0.60, mu_d=1.00,
        p_sync=0.40, ref_idx=2,
        theta_it=0.05, sigma_it_frac=0.03,
        hvac_frac=0.15, chiller_frac=0.20, aux_frac=0.05,
        tau_hvac=60.0, tau_chiller=120.0,
        theta_aux=0.005, sigma_aux_frac=0.01,
        seed=42):
    rng = np.random.default_rng(seed)
    n_sites = len(bus_ids)
    p_rated = np.asarray(p_rated, dtype=float)
    P_IT_bar = alpha_it * mu_d * p_rated           # 120 / 135 / 150 MW

    # 相位表：顺序 compute → grad_sync → checkpoint → prefetch
    # 相位功率偏移 δ_k 与持续时间 T_k（示例值）
    delta_tbl = np.array([+0.22, -0.12, -0.12, +0.02])
    dur_tbl   = np.array([18.0,   2.5,   0.8,   3.5 ])
    n_phase   = len(delta_tbl)
    phase_jitter = 0.15

    # 每站初始相位与计时，随机初始，避免全体同相
    phase = rng.integers(0, n_phase, size=n_sites)
    timer = rng.uniform(0.0, dur_tbl[phase])
    phase_duration = dur_tbl[phase] * rng.uniform(
        1.0 - phase_jitter, 1.0 + phase_jitter, size=n_sites)

    # OU 精确离散系数（ξ 表示 IT 的相对偏置，无量纲）
    a_ou = np.exp(-theta_it * dt)
    b_ou = sigma_it_frac * np.sqrt((1.0 - a_ou**2) / (2.0 * theta_it))
    xi   = np.zeros(n_sites)

    # Fast independent OU component; sigma_fast_frac is its stationary std.
    theta_fast = 5.0
    sigma_fast_frac = 0.015
    a_fast = np.exp(-theta_fast * dt)
    b_fast = sigma_fast_frac * np.sqrt(1.0 - a_fast**2)
    xi_fast = np.zeros(n_sites)

    # 冷却一阶滞后离散系数
    a_hvac    = np.exp(-dt / tau_hvac)
    a_chiller = np.exp(-dt / tau_chiller)
    P_hvac    = hvac_frac    * p_rated
    P_chiller = chiller_frac * p_rated

    # 辅助负荷慢 OU
    a_aux = np.exp(-theta_aux * dt)
    b_aux = sigma_aux_frac * np.sqrt((1.0 - a_aux**2) / (2.0 * theta_aux))
    xi_aux = np.zeros(n_sites)

    out = np.zeros((n_steps, n_sites))
    for n in range(n_steps):
        # (1) 参考站相位推进 → 触发同步事件
        if timer[ref_idx] >= phase_duration[ref_idx]:
            phase[ref_idx] = (phase[ref_idx] + 1) % n_phase
            timer[ref_idx] = 0.0
            phase_duration[ref_idx] = dur_tbl[phase[ref_idx]] * rng.uniform(
                1.0 - phase_jitter, 1.0 + phase_jitter)
            for i in range(n_sites):
                if i != ref_idx and rng.random() < p_sync:
                    phase[i] = phase[ref_idx]
                    timer[i] = 0.0
                    phase_duration[i] = dur_tbl[phase[i]] * rng.uniform(
                        1.0 - phase_jitter, 1.0 + phase_jitter)

        # (2) 非参考站独立推进（正常切换）
        for i in range(n_sites):
            if i == ref_idx:
                continue
            if timer[i] >= phase_duration[i]:
                phase[i] = (phase[i] + 1) % n_phase
                timer[i] = 0.0
                phase_duration[i] = dur_tbl[phase[i]] * rng.uniform(
                    1.0 - phase_jitter, 1.0 + phase_jitter)

        # (3) 计时累加（含刚同步/切换的站，起始计 0）
        timer += dt

        # (4) IT 功率 = 基准 × (1 + δ_phase + ξ)
        delta = delta_tbl[phase]
        xi = a_ou * xi + b_ou * rng.standard_normal(n_sites)
        xi_fast = a_fast * xi_fast + b_fast * rng.standard_normal(n_sites)
        P_IT = P_IT_bar * (1.0 + delta + xi)

        # (5) 冷却目标跟随 IT 的低频相对偏差，一阶滞后
        it_dev = P_IT / P_IT_bar - 1.0
        hvac_target    = hvac_frac    * p_rated * (1.0 + it_dev)
        chiller_target = chiller_frac * p_rated * (1.0 + it_dev)
        P_hvac    = a_hvac    * P_hvac    + (1.0 - a_hvac)    * hvac_target
        P_chiller = a_chiller * P_chiller + (1.0 - a_chiller) * chiller_target

        # (6) 辅助负荷
        xi_aux = a_aux * xi_aux + b_aux * rng.standard_normal(n_sites)
        P_aux  = aux_frac * p_rated * (1.0 + xi_aux)

        P_fast = xi_fast * p_rated
        out[n, :] = P_IT + P_hvac + P_chiller + P_aux + P_fast

    return out


# ============================================================
#  传统基线对照：每站独立 OU，无相位、无跨站同步
# ============================================================
def generate_baseline_signal(
        n_steps, dt,
        bus_ids=(4, 20, 21),
        p_rated=(200.0, 225.0, 250.0),
        theta=0.05, sigma_bi=0.04,
        seed=42):
    rng = np.random.default_rng(seed)
    n_sites = len(bus_ids)
    p_rated = np.asarray(p_rated, dtype=float)

    a = np.exp(-theta * dt)
    b = np.sqrt((1.0 - a**2) / (2.0 * theta))       # 无量纲，σ=1
    xi = np.zeros(n_sites)
    out = np.zeros((n_steps, n_sites))
    for n in range(n_steps):
        xi = a * xi + b * rng.standard_normal(n_sites)
        out[n, :] = p_rated * (1.0 + sigma_bi * xi)
    return out
