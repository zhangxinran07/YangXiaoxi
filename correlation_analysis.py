# correlation_analysis.py
# 作用：对 PSSE 输出的三条母线有功负荷轨迹做论文中的相关性分析
# 输出：correlation_results/ 下的 png 和 csv

import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch, csd

script_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(script_dir, 'correlation_results')

def _find_load_p_columns(df, buses):
    """从 df 列名中自动找每条母线的有功负荷通道，例如 BUS4 S P / BUS4 PLOAD。"""
    cols = []
    for b in buses:
        cand = [c for c in df.columns if re.search(rf'\bBUS\s*{b}\b', str(c).upper())]
        injected = [c for c in cand
                    if 'INJECT' in str(c).upper()
                    and 'Q' not in str(c).upper()]
        if injected:
            cols.append(injected[0])
            continue
        # 优先匹配 S P / PLOAD，且排除无功、MVA、电机 MA/MB/MC
        pref = [c for c in cand
                if ('S P' in str(c).upper() or 'PLOAD' in str(c).upper())
                and 'Q' not in str(c).upper()
                and 'MVA' not in str(c).upper()]
        if not pref:
            pref = [c for c in cand
                    if ' P' in str(c).upper()
                    and not any(x in str(c).upper() for x in ['Q', 'MVA', 'MA ', 'MB ', 'MC '])]
        if not pref:
            raise ValueError(f"未找到 BUS{b} 的有功负荷列，候选列：{cand}")
        cols.append(pref[0])
    return cols


def _modal_metrics(R):
    """对相关/带限相关矩阵做特征分解，返回 lambda、U、rho_s、r_eff。"""
    w, U = np.linalg.eigh(R)
    idx = np.argsort(w)[::-1]
    w, U = w[idx], U[:, idx]
    rho_s = w[0] / np.sum(w)
    r_eff = (np.sum(w) ** 2) / np.sum(w ** 2)
    return w, U, rho_s, r_eff


def _plot_corr(R, labels, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=150)
    im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_title(title, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f'{R[i, j]:.2f}', ha='center', va='center', fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def analyze_ai_load_correlation(df, buses=(4, 20, 21), out_dir=out_dir,
                                fs=None, load_cols=None, bands=None):
    """
    df: PSSE 返回的 DataFrame，第一列时间，其余为通道
    buses: 三条数据中心母线
    out_dir: 结果文件夹
    fs: 采样频率；None 时从时间列自动估计
    load_cols: 可显式指定三条有功列；None 时自动查找
    bands: 默认 Omega1=(0,0.134), Omega2=(0.134,1), Omega3=(1,30)
    """
    os.makedirs(out_dir, exist_ok=True)
    labels = [f'BUS{b}' for b in buses]

    # 1) 取时间与三条有功负荷列
    time_col = 'time' if 'time' in df.columns else df.columns[0]
    if load_cols is None:
        load_cols = _find_load_p_columns(df, buses)
    t = df[time_col].to_numpy(dtype=float)
    X = df[load_cols].to_numpy(dtype=float)

    # 去重、按均匀时间网格重采样，保证 Welch/CSD 等间隔
    if len(t) < 16 or not np.isfinite(t).all() or not np.isfinite(X).all():
        raise ValueError("Need at least 16 finite samples")
    # Prefer post-event samples for duplicate time stamps.
    t, idx = np.unique(t[::-1], return_index=True)
    X = X[::-1][idx, :]
    if len(t) < 16 or np.any(np.std(X, axis=0) == 0):
        raise ValueError("Insufficient times or constant load channel")
    dt = np.median(np.diff(t))
    if fs is None:
        fs = 1.0 / dt
    elif not np.isclose(fs * dt, 1.0):
        raise ValueError("fs does not match the time axis")
    t_u = np.arange(t[0], t[-1] + 0.5 * dt, dt)
    X_u = np.column_stack([np.interp(t_u, t, X[:, i]) for i in range(X.shape[1])])
    Xc = X_u - X_u.mean(axis=0, keepdims=True)

    # 2) 时域全带相关矩阵 + 特征分解
    R = np.corrcoef(Xc.T)
    w_full, U_full, rho_s_full, r_eff_full = _modal_metrics(R)
    pd.DataFrame(R, index=labels, columns=labels).to_csv(
        os.path.join(out_dir, 'full_band_correlation.csv'), float_format='%.6f')

    # 3) Welch 自谱/交叉谱，计算两两相干和网络平均相干
    nper = min(4096, len(Xc) // 8)
    if nper < 2:
        raise ValueError("至少需要 16 个均匀采样的数据点才能估计多段相干。")
    noverlap = nper // 2
    f, Pxx = welch(Xc, fs=fs, nperseg=nper, noverlap=noverlap,
                   detrend='constant', axis=0)
    cross = {}
    gamma_pairs = []
    for i in range(len(buses)):
        for j in range(i + 1, len(buses)):
            _, Pxy = csd(Xc[:, i], Xc[:, j], fs=fs, nperseg=nper,
                         noverlap=noverlap,
                         detrend='constant')
            cross[i, j] = Pxy
            den = np.maximum(Pxx[:, i] * Pxx[:, j], 1e-30)
            gamma_pairs.append(np.abs(Pxy) ** 2 / den)
    gamma_avg = np.mean(gamma_pairs, axis=0)
    pd.DataFrame({'f_Hz': f, 'gamma_avg': gamma_avg}).to_csv(
        os.path.join(out_dir, 'coherence_avg.csv'), index=False, float_format='%.8f')

    # 4) 三个频带的带限相关矩阵 + 特征分解
    if bands is None:
        bands = {'Omega1': (0.0, 0.134), 'Omega2': (0.134, 1.0), 'Omega3': (1.0, 30.0)}
    band_metrics = {}
    band_mats = {}
    for name, (lo, hi) in bands.items():
        hi = min(hi, fs / 2.0 * 0.95)
        # Real cross-power = zero-lag covariance. Half-open bands avoid double counting.
        mask = (f >= lo) & (f < hi)
        if not np.any(mask):
            raise ValueError(f"No Welch bin in {name}. Increase the record length.")
        powers = Pxx[mask].sum(axis=0)
        if np.any(powers <= 0):
            raise ValueError(f"Zero band power in {name}")
        C = np.eye(len(buses))
        for (i, j), Pxy in cross.items():
            C[i, j] = C[j, i] = Pxy[mask].real.sum() / np.sqrt(powers[i] * powers[j])
        w_b, _, rho_s_b, r_eff_b = _modal_metrics(C)
        band_mats[name] = C
        band_metrics[name] = {'rho_s': rho_s_b, 'r_eff': r_eff_b}
        pd.DataFrame(C, index=labels, columns=labels).to_csv(
            os.path.join(out_dir, f'bandlimited_correlation_{name}.csv'), float_format='%.6f')

    # 5) 聚合标准差和方差放大
    P_agg = X_u.sum(axis=1)
    sigma_agg = np.std(P_agg, ddof=1)
    sigma_ind = np.sqrt(np.sum(np.var(X_u, axis=0, ddof=1)))
    agg_ratio = sigma_agg / sigma_ind

    metrics = pd.DataFrame([
        {'item': 'full_band', 'rho_s': rho_s_full, 'r_eff': r_eff_full},
        *[{'item': k, 'rho_s': v['rho_s'], 'r_eff': v['r_eff']} for k, v in band_metrics.items()],
        {'item': 'aggregate', 'rho_s': np.nan, 'r_eff': np.nan},
    ])
    metrics.to_csv(os.path.join(out_dir, 'metrics.csv'), index=False, float_format='%.6f')
    pd.DataFrame([{'sigma_agg': sigma_agg, 'sigma_independent': sigma_ind,
                   'agg_ratio': agg_ratio, 'variance_ratio': agg_ratio**2}]).to_csv(
        os.path.join(out_dir, 'aggregate_variance.csv'), index=False, float_format='%.6f')

    # 6) 绘图
    # 6.1 三条母线有功时序
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for i, lab in enumerate(labels):
        ax.plot(t_u, X_u[:, i], lw=0.8, label=lab)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Active load (p.u.)')
    ax.set_title('AI data center active load trajectories')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'load_trajectories.png'))
    plt.close(fig)

    # 6.2 全带相关矩阵
    _plot_corr(R, labels, 'Full-band correlation', os.path.join(out_dir, 'full_band_correlation.png'))

    # 6.3 网络平均相干谱
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(f, gamma_avg, lw=1.0)
    for name, (lo, hi) in bands.items():
        ax.axvspan(lo, min(hi, fs / 2.0 * 0.95), alpha=0.08, label=name)
    ax.set_xlim(0, min(30, fs / 2.0 * 0.95))
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel(r'$\bar{\gamma}^2(f)$')
    ax.set_title('Network-average coherence')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'coherence_avg.png'))
    plt.close(fig)

    # 6.4 三个带限相关矩阵
    for name, C in band_mats.items():
        _plot_corr(C, labels, f'Band-limited correlation {name}',
                   os.path.join(out_dir, f'bandlimited_correlation_{name}.png'))

    # 6.5 特征值谱
    fig, ax = plt.subplots(figsize=(4.5, 3.5), dpi=150)
    ax.bar(np.arange(1, len(w_full) + 1), w_full, alpha=0.7)
    ax.set_xlabel('Mode index')
    ax.set_ylabel('Eigenvalue')
    ax.set_title('Full-band correlation eigenvalues')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'eigenvalues_full_band.png'))
    plt.close(fig)

    return {
        'load_cols': load_cols, 'fs': fs,
        'R': R, 'rho_s_full': rho_s_full, 'r_eff_full': r_eff_full,
        'band_mats': band_mats, 'band_metrics': band_metrics,
        'sigma_agg': sigma_agg, 'sigma_ind': sigma_ind, 'agg_ratio': agg_ratio, 'variance_ratio': agg_ratio**2,
        'out_dir': out_dir
    }
