"""IEEE39_RE dynamic simulation and post-processing."""
from pathlib import Path
import pandas as pd
from correlation_analysis import analyze_ai_load_correlation
from prony_flow_analysis import analyze_simulation

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "prony_flow_analysis_results"
BUSES = (4, 20, 21)


def analyze(df, out=OUT):
    analysis = analyze_simulation(df, out)
    cols = [f"BUS{bus} INJECT PLOAD" for bus in BUSES]
    rows = []
    for start in (0, 1, 50):
        x = df.loc[df.iloc[:, 0].between(start, 200), cols]
        ratio = x.sum(axis=1).var() / x.var().sum()
        r = x.corr().values
        rows.append(dict(start_s=start, end_s=200, n=len(x), std_ratio=ratio**0.5,
                         variance_ratio=ratio, r4_20=r[0,1], r4_21=r[0,2], r20_21=r[1,2]))
    pd.DataFrame(rows).to_csv(Path(out) / "window_comparison.csv", index=False)
    window = df.loc[df.iloc[:, 0].between(50, 200)]
    res = analyze_ai_load_correlation(
        window, buses=BUSES, out_dir=Path(out) / "correlation_results")
    print("Window 50-200 s, samples:", analysis["sample_count"])
    print("Injected active loads (p.u.):", res["load_cols"])
    print("Std. dev. ratio:", res["agg_ratio"], "Variance ratio:", res["variance_ratio"])
    print("Output:", out)
    return res


if __name__ == "__main__":
    import psse_dynamic as ps_d

    df, d_para = ps_d.run_psse_simulation(
        simulation_type="ambient", study="IEEE39_RE", total_time=200,
        ld_con_chng_buses=[3], ld_con_chng_indexes=[[40, 41, 42, 44, 46]],
        ld_con_chng_values=[[0.00, 1.8, 0.22, 0.08, 0.2]],
        dc_bus_ids=BUSES, filter_cutoff_frequency=40.0)
    df.to_pickle(ROOT / "data_ma.pkl")
    d_para.to_pickle(ROOT / "para.pkl")
    analyze(df)
