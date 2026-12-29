# 杨孝溪 · AI 数据中心负荷与 IEEE 39 节点电网

本项目研究三个数据中心的任务同步如何影响聚合功率，以及电压和线路潮流怎样响应。基于 26.6.21 工程整理。后续修改维护在本仓库的 `main` 分支。

**[50 Hz 双机单笼模型与算力站独立量测](five/METER.md)**　当前模型使用独立的站端母线 104、120、121，每站仅含五个负荷成分。原电网背景负荷留在上级母线。附[静态与动态近似误差](reference/five/single_meter.csv)和[小扰动仿真数据](reference/five/single_meter.npz)。

**[50 Hz 五成分模型与站内 WECC 对照](five/README.md)**　历史对照入口为 `five/run_five.py`。保留独立 UPS、变频器、恒转矩电机、平方转矩电机和静负荷，附[低电压响应图](reference/five/response.png)、[实测耗时](reference/five/timing.csv)与[LF 和容量核查](reference/five/bases.csv)。以下历史研究保留原 60 Hz 口径。

**[自定义冷却变频器 XVFDBL](drive/README.md)** 在方案 C 的三站 ID 4 上加入直流储能、转矩控制和转动惯量。含 [33 组仿真](reference/drive/grid.csv)、[对比图](reference/drive/response.png)和 [Fortran 源码](drive/xvfd.f90)。从 `drive/run_cases.py` 进入，原模型保留作对照。

**[方案 C 混合模型及 A、B、C 低电压对比](hybrid/README.md)** 在三站保留独立的站内 WECC 支路，比较 UPS 退出、工频电动机失速和再加速。查看[电动机转速与无功](reference/hybrid/overview.png)、[提前重连与过压退出](reference/hybrid/retrip.png)及[工况表](reference/hybrid/grid.csv)。入口为 `hybrid/run.py`。

**[90% UPS 与 10% 冷却 VFD 分支模型及低电压试验](split/README.md)** 每站两条独立 PERC1 支路。比较单点故障下的集中退出、UPS 错峰与快速恢复，附 [结果图](reference/split/response.png)、[逐支路记录](reference/split/events.csv)和可离线复算的十机通道。入口为 `split/run.py`。

**[三站独立 PERC1 模型与对照试验](perc1/README.md)** 已在 PSS/E 35.5 跑通。保留 WECC 背景负荷，BUS4、20、21 各加一个独立站端模型。1.02 Hz 受迫放大仍在，明显差异出现在电压暂降后的取电中止与恢复。入口为 `perc1/run.py`，原入口保留作对照。

[原版共振与阻尼试验](resonance/README.md)，含逐站正弦、脉冲、停激和数值可靠性检查。

[初次诊断报告](DIAGNOSIS.md)记录了原工况。200 秒仿真已复现。50–200 秒内，三站聚合功率方差约为各站方差之和的 1.592 倍。这个比值描述负荷波动，无法单独证明电网阻尼下降或发生共振。

## 无需 PSS/E 的复核

使用 Python 3.9 环境，进入仓库根目录运行下列命令。

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python offline_check.py
```

`load_signals.py` 生成任务相位与 Ornstein–Uhlenbeck（OU）负荷。`offline_check.py` 对比三种输入，各取 20 个种子。可直接查看复跑的[窗口对比](reference/window_comparison.csv)、[通道统计](reference/signal_stats.csv)、[频谱峰值](reference/fft_top_peaks.csv)和[拟合极点](reference/prony_modes.csv)。

## 完整动态仿真

复核环境为 Windows、PSS/E 35.5 和 Python 3.9.25。需自行安装有许可的 PSS/E 及其 Python 接口。将 `PSSPY_PATH` 指向对应的 PSSPY39 文件夹。脚本默认查找 D 盘安装目录。若需隔离算例，请将 `Cases/IEEE39` 复制到可写目录并将 `PSSE_CASE_DIR` 设为该副本的绝对路径。

```powershell
python main.py
```

- 默认在母线 4、20、21 的负荷 ID 2 上输入合成负荷。积分步长 2 ms，输入每 10 ms 更新，约 1 s 时同时投入。默认随机种子 42，同步概率 0.40。
- `psse_dynamic.py` 读取 SAV 和两个 DYR，写入同名日志、OUT、转换算例和快照。重复运行会覆盖本地结果。原始 OUT 约 198 MB。
- `main.py` 写出 `data_ma.pkl`、`para.pkl` 和 `prony_flow_analysis_results/`。只读取自己生成或可信来源的 pickle。时间窗为 50–200 s，相关性结果在其 `correlation_results/` 子目录。表中负荷通道以 p.u. 表示，支路有功以 MW 表示。
- `reference/` 保存本次复跑的汇总表，运行脚本不会改动这些表。若更新基准，请在同一次提交说明算例、种子、时间窗、指标变化和验证方法。

## 自备测量序列

```powershell
python dc_load_feature_analysis.py local/load.csv --order 10 --out local/fit10
```

CSV 需要 `total_load_MW` 或 `数据中心总负荷MW` 列，建议提供以秒计的严格递增 `timestamp`。缺少时间戳时脚本会提示并假设等间隔 10 Hz。描述性分析按 0.1 s 线性插值，遇到超过 0.5 s 的间隔会告警。长缺口宜分段检查。

如需短时回放，可在 `run_psse_simulation` 中设置 `dc_signal_mode="csv", csv_path="local/load.csv"`。三站默认均分一条总负荷，前 1 秒仍遵循原投入时序。回放区间存在超过 0.5 秒的缺口或数据不足时会停止。该模式只能检查输入与响应链路，无法估计真实站间同步程度。

## 项目范围

公开内容包括研究脚本、IEEE39_RE 仿真输入、合成工况汇总和测试。原始实测文件、工作记录、厂商演示程序、旧 Git 历史与大型输出保留在原归档。附带的 `b2b_simu.py`、`identification.py`、`psse_static.py`、`do_simulation.py` 是历史探索脚本，部分依赖本地路径及额外软件，未纳入本轮运行验证。主流程从 `main.py` 启动。
