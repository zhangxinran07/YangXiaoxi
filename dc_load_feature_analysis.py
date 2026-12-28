import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_signals import measured_series
import argparse
import os
from scipy.linalg import lstsq
from scipy.signal import detrend, butter, filtfilt

# 避免中文字体报错（可选）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 1. 读取与预处理 ----------------
script_dir = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description="Estimate load features from MW readings.")
parser.add_argument("csv", nargs="?", default=os.path.join(script_dir, "dc_load_signal.csv"))
parser.add_argument("--order", type=int, default=10)
parser.add_argument("--out", default=os.path.join(script_dir, "feature_analysis_result"))
args = parser.parse_args()
times, observed, actual = measured_series(args.csv)
dt = 0.1
fs = 1 / dt
t = np.arange(int(np.floor(times[-1]/dt)) + 1) * dt
signal = np.interp(t, times, observed)
N = len(t)
if not 1 < args.order < N // 5:
    raise ValueError("Choose an order >= 2 and provide a longer sequence")
if not actual:
    print("No timestamp column. Assuming a uniform 10 Hz grid.")
if np.max(np.diff(times)) > 0.5:
    print("Warning: gaps over 0.5 s interpolated for descriptive analysis only.")

# 去均值 + 去线性趋势
x_detrend = detrend(signal - np.mean(signal))

# 【新增】低通滤波：截止频率设为 2.5 Hz，去除高频毛刺噪声
# 这样可以让后续的 FFT 和 Prony 分析专注于 0.1-2 Hz 的低频主频特征
b, a = butter(N=4, Wn=2.5, fs=fs, btype='low')
x = filtfilt(b, a, x_detrend)

# ---------------- 2. FFT分析 ----------------
freqs = np.fft.rfftfreq(N, d=dt)
fft_amp = np.abs(np.fft.rfft(x)) * 2 / N
mask = (freqs >= 0) & (freqs <= 5)          # 采样率10Hz，关注0-5Hz
freqs_fft, fft_amp = freqs[mask], fft_amp[mask]

# 主频（0.1-2Hz范围内最大峰）
mask_band = (freqs_fft >= 0.1) & (freqs_fft <= 2)
if np.any(mask_band):
    idx = np.argmax(fft_amp[mask_band])
    f_peak = freqs_fft[mask_band][idx]
    a_peak = fft_amp[mask_band][idx]
else:
    f_peak, a_peak = np.nan, np.nan

# 频带能量
band_edges = [(0,0.5), (0.5,1), (1,1.5), (1.5,2), (2,5)]
band_energy = {}
for lo, hi in band_edges:
    m = (freqs_fft >= lo) & (freqs_fft < hi)
    band_energy[f'{lo}-{hi}Hz'] = float(np.sum(fft_amp[m]**2))

# ---------------- 3. Prony分析 ----------------
def prony(x, p, dt):
    """简化Prony：线性预测求极点，最小二乘求残差"""
    N = len(x)
    X = np.zeros((N - p, p))
    for i in range(p):
        X[:, i] = x[p - i - 1: N - i - 1]
    y = x[p:]
    a, _, _, _ = lstsq(X, y)
    roots = np.roots(np.concatenate(([1], -a)))          # 特征多项式
    Z = np.vander(roots, N, increasing=True).T
    if not np.isfinite(Z).all():
        raise ValueError("Unstable Prony fit. Reduce order or shorten the window.")           # Vandermonde
    R, _, _, _ = lstsq(Z, x)
    return roots, R

p = args.order
roots, R = prony(x, p, dt)

# 离散极点 -> 连续时间参数
s = np.log(roots.astype(complex)) / dt
freqs_p = np.imag(s) / (2 * np.pi)
damping = -np.real(s) / np.abs(s)
amps = np.abs(R)
phases = np.angle(R)

# 【修改】过滤频段：只保留 0.1 ~ 4.5 Hz，剔除 0Hz(均值) 和 5Hz(奈奎斯特) 的虚假模式
mask_f = (freqs_p >= 0.1) & (freqs_p <= 4.5)
freqs_p, damping, amps, phases, roots_f = freqs_p[mask_f], damping[mask_f], amps[mask_f], phases[mask_f], roots[mask_f]
if len(amps) > 0:
    mask_a = amps > 0.01 * np.max(amps)
    freqs_p, damping, amps, phases, roots_f = freqs_p[mask_a], damping[mask_a], amps[mask_a], phases[mask_a], roots_f[mask_a]

# ---------------- 4. 伪能量 ----------------
# 对每个离散模态 z，伪能量 ~ |R|^2 / |1 - |z|^2|；分母越小，模态越“显眼”
if len(roots_f) > 0:
    pseudo = amps**2 / (np.abs(1 - np.abs(roots_f)**2) + 1e-12)
    pseudo_norm = pseudo / np.max(pseudo)
else:
    pseudo_norm = np.array([])

# 按伪能量降序排列
if len(pseudo_norm) > 0:
    order = np.argsort(pseudo_norm)[::-1]
    freqs_p, damping, amps, phases, pseudo_norm = (
        freqs_p[order], damping[order], amps[order], phases[order], pseudo_norm[order])

# ---------------- 5. 输出文件夹与绘图 ----------------
script_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = args.out
os.makedirs(out_dir, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# 原始信号图（保留原始未滤波信号，方便对比）
axes[0, 0].plot(t, signal, lw=0.8, color='gray', alpha=0.6, label='Original Raw')
axes[0, 0].plot(t, x + np.mean(signal), lw=1.0, color='blue', alpha=0.8, label='Filtered')
axes[0, 0].set_xlabel('Time (s)'); axes[0, 0].set_ylabel('Power (MW)')
axes[0, 0].set_title('Original vs Filtered Signal'); axes[0, 0].legend()

axes[0, 1].plot(freqs_fft, fft_amp)
if not np.isnan(f_peak):
    axes[0, 1].axvline(f_peak, color='r', ls='--', label=f'Peak: {f_peak:.3f} Hz')
axes[0, 1].set_xlabel('Frequency (Hz)'); axes[0, 1].set_ylabel('Amplitude')
axes[0, 1].set_title('FFT Spectrum (Filtered)'); axes[0, 1].legend()

if len(freqs_p) > 0:
    axes[1, 0].scatter(freqs_p, damping, s=amps * 100, alpha=0.6, color='tab:orange')
axes[1, 0].set_xlabel('Frequency (Hz)'); axes[1, 0].set_ylabel('Damping Ratio')
axes[1, 0].set_title('Prony Modes (size ~ amplitude)'); axes[1, 0].grid(True)

if len(pseudo_norm) > 0:
    axes[1, 1].bar(range(len(pseudo_norm)), pseudo_norm, color='tab:green')
axes[1, 1].set_xlabel('Mode Index'); axes[1, 1].set_ylabel('Normalized Pseudo-energy')
axes[1, 1].set_title('Pseudo-energy of Modes')

plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'analysis_plots.png'), dpi=150)
plt.close()

# ---------------- 6. 保存参数 ----------------
params = {"source_samples": len(observed), "source_end_s": times[-1],
          "timestamp_available": actual, "max_interval_s": np.max(np.diff(times)),
          "gaps_over_0.5s": np.count_nonzero(np.diff(times) > 0.5),
          "prony_order": p, "FFT_peak_freq_Hz": f_peak, "FFT_peak_amp_MW": a_peak}
for k, v in band_energy.items():
    params[f'FFT_band_energy_{k}'] = v

prony_df = pd.DataFrame({
    'Frequency_Hz': freqs_p,
    'Damping_Ratio': damping,
    'Residue_abs_MW': amps,
    'Phase_rad': phases,
    'Pseudo_Energy_Norm': pseudo_norm
})
prony_df.to_csv(os.path.join(out_dir, 'prony_modes.csv'), index=False)

with open(os.path.join(out_dir, 'summary_params.txt'), 'w', encoding='utf-8') as f:
    for k, v in params.items():
        f.write(f'{k}: {v}\n')
    f.write('\nTop Prony modes (by pseudo-energy):\n')
    f.write(prony_df.head(10).to_string(index=False))

print(f'分析完成，结果已保存至 {out_dir}/')
