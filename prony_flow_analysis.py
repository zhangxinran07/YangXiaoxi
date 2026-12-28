"""Analyze load, voltage, and selected branch-flow signals after 50 seconds."""

import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import detrend, find_peaks


ANALYSIS_START = 50.0
ANALYSIS_END = 200.0
LOAD_BUSES = (4, 20, 21)
VOLTAGE_BUSES = (2, 3, 4, 14, 16, 17, 20, 21, 22)
LINES = ((16, 17), (16, 19), (17, 18), (2, 3), (3, 4), (4, 14), (21, 22))


def _match_load_column(columns, bus):
    matches = [
        column for column in columns
        if re.search(rf'\bBUS\s*{bus}\b', str(column).upper())
        and 'INJECT' in str(column).upper()
        and 'P' in str(column).upper()
        and 'Q' not in str(column).upper()
    ]
    if not matches:
        raise ValueError(f'No injected active-load channel found for bus {bus}.')
    return matches[0]


def _match_voltage_column(columns, bus):
    matches = [
        column for column in columns
        if re.search(rf'\bVOLT\s*{bus}\b', str(column).upper())
    ]
    return matches[0] if matches else None


def _match_branch_columns(columns, from_bus, to_bus, quantity):
    matches = []
    for column in columns:
        name = str(column).upper()
        bus_numbers = set(re.findall(r'\d+', name))
        if str(from_bus) not in bus_numbers or str(to_bus) not in bus_numbers:
            continue
        # PSS/E 自动生成的支路通道名为 "POWR 16 TO 17 CKT '1 '" /
        # "VARS 16 TO 17 CKT '1 '"，自定义通道可能用独立的 P / Q 标记
        if quantity == 'P':
            is_quantity = bool(re.search(r'(^|[\s_])(POWR|P)($|[\s_\-])', name))
        else:
            is_quantity = bool(re.search(r'(^|[\s_])(VARS|Q)($|[\s_\-])', name))
        if is_quantity:
            matches.append(column)
    return matches


def _get_signals(df):
    time_column = 'time' if 'time' in df.columns else df.columns[0]
    signal_columns = {}
    categories = {}

    for bus in LOAD_BUSES:
        column = _match_load_column(df.columns, bus)
        label = f'Load input BUS{bus} P'
        signal_columns[label] = column
        categories[label] = 'load'

    for bus in VOLTAGE_BUSES:
        column = _match_voltage_column(df.columns, bus)
        if column is not None:
            label = f'Voltage BUS{bus}'
            signal_columns[label] = column
            categories[label] = 'voltage'

    for from_bus, to_bus in LINES:
        for quantity in ('P', 'Q'):
            columns = _match_branch_columns(
                df.columns, from_bus, to_bus, quantity)
            if not columns:
                raise ValueError(
                    f'No {quantity} flow channel found for line '
                    f'{from_bus}-{to_bus}. Available channel labels should '
                    'include both bus numbers and a P or Q marker.'
                )
            for index, column in enumerate(columns, start=1):
                suffix = f' end {index}' if len(columns) > 1 else ''
                label = f'Line {from_bus}-{to_bus} {quantity}{suffix}'
                signal_columns[label] = column
                categories[label] = 'line_p' if quantity == 'P' else 'line_q'

    return time_column, signal_columns, categories


def _fft_spectrum(values, dt):
    centered = detrend(np.asarray(values, dtype=float), type='linear')
    window = np.hanning(len(centered))
    amplitude = np.abs(np.fft.rfft(centered * window)) * 2.0 / window.sum()
    frequencies = np.fft.rfftfreq(len(centered), d=dt)
    return centered, frequencies, amplitude


def _top_fft_peaks(label, category, frequencies, amplitude, count=5):
    valid = (frequencies >= 0.01) & (frequencies <= 30.0)
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) == 0:
        return []
    peaks, _ = find_peaks(amplitude[valid])
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(amplitude[valid]))])
    peak_indices = valid_indices[peaks]
    peak_indices = sorted(
        peak_indices, key=lambda index: amplitude[index], reverse=True)
    return [
        {
            'signal': label,
            'category': category,
            'rank': rank,
            'frequency_Hz': frequencies[index],
            'amplitude': amplitude[index],
        }
        for rank, index in enumerate(peak_indices[:count], start=1)
    ]


def _prony_modes(label, category, centered, frequencies, spectrum, dt, order=20):
    n_samples = len(centered)
    if n_samples <= order * 5:
        return []

    rows = np.column_stack([
        centered[order - offset - 1:n_samples - offset - 1]
        for offset in range(order)
    ])
    coefficients, _, _, _ = np.linalg.lstsq(
        rows, centered[order:], rcond=None)
    roots = np.roots(np.r_[1.0, -coefficients])
    continuous_poles = np.log(roots.astype(complex)) / dt
    natural_frequency = np.abs(continuous_poles)
    mode_frequency = np.imag(continuous_poles) / (2.0 * np.pi)
    damping = -np.real(continuous_poles) / np.maximum(natural_frequency, 1e-12)
    in_band = (
        (mode_frequency > 0.01)
        & (mode_frequency <= 30.0)
    )
    indices = np.flatnonzero(in_band)
    indices = sorted(indices, key=lambda i: abs(mode_frequency[i]))
    modes = []
    for index in indices:
        nearest = int(np.argmin(np.abs(frequencies - mode_frequency[index])))
        modes.append({
            'signal': label,
            'category': category,
            'frequency_Hz': mode_frequency[index],
            'damping_ratio': damping[index],
            'decaying_fit': bool(abs(roots[index]) < 1.0),
            'fft_amplitude_near_mode': spectrum[nearest],
        })
    return modes


def analyze_simulation(df, out_dir, start_time=ANALYSIS_START,
                       end_time=ANALYSIS_END):
    """Write post-start time plots, FFT peak tables, and Prony mode tables."""
    os.makedirs(out_dir, exist_ok=True)
    time_column = 'time' if 'time' in df.columns else df.columns[0]
    time = pd.to_numeric(df[time_column], errors='coerce').to_numpy()
    valid_time = np.isfinite(time)
    time = time[valid_time]
    source = df.loc[valid_time].copy()
    order = np.argsort(time)
    time = time[order]
    source = source.iloc[order]

    if len(time) < 3 or time[-1] < end_time or time[0] > start_time or start_time >= end_time:
        raise ValueError(
            f'Incomplete or invalid time window {start_time}-{end_time} s. '
            f'at least {end_time:g} s is required for this analysis.'
        )
    time_column, signal_columns, categories = _get_signals(df)
    mask = (time >= start_time) & (time <= end_time)
    time = time[mask]
    source = source.iloc[np.flatnonzero(mask)]
    if len(time) < 4:
        raise ValueError("Too few samples in analysis window")
    dt = float(np.median(np.diff(time)))
    if dt <= 0 or not np.allclose(np.diff(time), dt, rtol=1e-3, atol=1e-8):
        raise ValueError('Analysis requires uniformly sampled simulation data.')

    signals = {
        label: pd.to_numeric(source[column], errors='coerce').to_numpy(dtype=float)
        for label, column in signal_columns.items()
    }

    units = {'load': 'p.u.', 'voltage': 'p.u.', 'line_p': 'MW', 'line_q': 'Mvar'}
    pd.DataFrame([
        {'signal': label, 'unit': units[categories[label]], 'min': values.min(),
         'mean': values.mean(), 'max': values.max(), 'std': values.std(ddof=1)}
        for label, values in signals.items()
    ]).to_csv(os.path.join(out_dir, 'signal_stats.csv'), index=False)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for label, values in signals.items():
        if categories[label] == 'load':
            axes[0].plot(time, values, linewidth=0.8, label=label)
        elif categories[label] == 'voltage':
            axes[1].plot(time, values, linewidth=0.8, label=label)
        else:
            axes[2].plot(time, values, linewidth=0.7, label=label)
    axes[0].set_ylabel('Active load (p.u.)')
    axes[0].set_title(f'Time series ({start_time:g}-{end_time:g} s)')
    axes[1].set_ylabel('Voltage (p.u.)')
    axes[2].set_ylabel('Branch P/Q (MW / Mvar)')
    axes[2].set_xlabel('Time (s)')
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'time_series_50_200s.png'), dpi=160)
    plt.close(fig)

    fft_rows = []
    prony_rows = []
    spectra = {}
    for label, values in signals.items():
        centered, frequencies, amplitude = _fft_spectrum(values, dt)
        spectra[label] = (frequencies, amplitude)
        fft_rows.extend(_top_fft_peaks(
            label, categories[label], frequencies, amplitude))
        prony_rows.extend(_prony_modes(
            label, categories[label], centered, frequencies, amplitude, dt))

    pd.DataFrame(fft_rows).to_csv(
        os.path.join(out_dir, 'fft_top_peaks.csv'), index=False)
    pd.DataFrame(prony_rows).to_csv(
        os.path.join(out_dir, 'prony_modes.csv'), index=False)

    plot_categories = (
        ('load', 'Load input'),
        ('voltage', 'Bus voltage'),
        ('line_p', 'Branch active power'),
        ('line_q', 'Branch reactive power'),
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for axis, (category, title) in zip(axes.flat, plot_categories):
        for label, (frequencies, amplitude) in spectra.items():
            if categories[label] != category:
                continue
            mask = (frequencies >= 0.01) & (frequencies <= 30.0)
            normalized = amplitude / max(float(np.max(amplitude[mask])), 1e-12)
            axis.plot(frequencies[mask], normalized[mask],
                      linewidth=0.7, label=label)
        axis.set_title(title)
        axis.set_ylabel('Normalized FFT amplitude')
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=6, ncol=2)
    for axis in axes[-1, :]:
        axis.set_xlabel('Frequency (Hz)')
    fig.suptitle(f'FFT comparison ({start_time:g}-{end_time:g} s)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'frequency_spectra_50_200s.png'), dpi=160)
    plt.close(fig)

    pd.DataFrame({
        'analysis_start_s': [start_time],
        'analysis_end_s': [end_time],
        'sample_interval_s': [dt],
        'sample_rate_Hz': [1.0 / dt],
        'sample_count': [len(time)],
    }).to_csv(os.path.join(out_dir, 'analysis_info.csv'), index=False)
    return {
        'out_dir': out_dir,
        'fft_peaks': os.path.join(out_dir, 'fft_top_peaks.csv'),
        'prony_modes': os.path.join(out_dir, 'prony_modes.csv'),
        'sample_interval_s': dt,
        'sample_count': len(time),
    }


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    result_dir = os.path.join(base_dir, 'prony_flow_analysis_results')
    data_path = os.path.join(base_dir, 'data_ma.pkl')
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f'No simulation data found at {data_path}. '
            'Run main.py to create the 200-second simulation first.'
        )
    result = analyze_simulation(pd.read_pickle(data_path), result_dir)
    print(f'Analysis results saved to: {result["out_dir"]}')
