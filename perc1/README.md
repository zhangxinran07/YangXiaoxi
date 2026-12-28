# 三站独立 PERC1 模型的对照试验

IEEE39_RE · 60 Hz · PSS/E 35.5 · 2026-12-28

**更换站端模型后，约 1.02 Hz 的受迫放大仍在，未检出方向稳定的阻尼下降。** 最明显的变化出现在低电压故障。BUS20 深度暂降 80 ms 时，独立 UPS 模型触发取电中止，两机相对转速绝对峰值由 99.33 增至 139.76 mHz。改用 1 ms 步长仍有约 40% 的增幅。这个结果取决于站端保护与恢复参数，不能直接外推到实际机房。

![相同电网下的强迫响应、停激阻尼、取电恢复和相对转速](../reference/perc1/comparison.png)

## 改了哪部分

原工程在三个站点把 WECC 复合负荷 `CMLDBLU2` 绑定在 ID 1，另用 ID 2 写入算力有功。三个节点的 WECC 电子负荷比例已为零。保留背景负荷，直接给 ID 2 绑定三个独立的 `PERCBL` 实例，避免扣减背景用电或重复添加算力。新增 ID 3 专用于外部扰动，稳态功率为零。新入口为 [run.py](run.py)，原框架通过 [setup](../resonance/simulate.py) 的可选参数接入。历史脚本仍可复现原版。

| 节点 | ID 1 | ID 2 稳态有功 | ID 2 模型基准容量 | ID 3 |
|---|---|---:|---:|---|
| BUS4 | 原 WECC | 212.00 MW | 424.00 MVA | 0 MW |
| BUS20 | 原 WECC | 245.10 MW | 490.20 MVA | 外部试验扰动 |
| BUS21 | 原 WECC | 276.41 MW | 552.82 MVA | 0 MW |

对照组 `pq` 沿用原指定有功接口，深度低压下 PSS/E 仍可能调整实际功率。`ups` 组在相同潮流、发电分配与总负荷 733.51 MW 下替换 ID 2 的动态特性。这里回答的是**同一运行点换模型**的影响。[上一轮试验](../resonance/README.md)检验了加负荷并重新分配发电的影响，两个问题应分开解读。

### 模型依据和边界

- [NERC LMWG 公开仓库](https://dev.azure.com/nerc/_git/LMWG_Resources?path=/Data_Center_Model_PERC1) 的 ISO-NE 过渡实现，使用 `PSSE_34_35_36_bridge_data_center_UDM_model_v2.zip` 中的 `PERC2_V35_V2.dll`。该文件名含 PERC2，实际加载的母线模型名为 `PERCBL`。模型选用 PERC1 欠压中止和重连逻辑，ICON 为 0、0。按 v2 样例用 175 个 CON、33 个 STATE、250 个 VAR。Rev7 说明的旧格式只有 173 个 CON，末尾两个无功超前滞后参数在 v2 中均置零。
- 参数采用 NERC LMWG 2026 年 7 月会议材料第 77–78 页 *Scenario 1 – UPS Model Using PERC1* 讨论稿。每站一个 UPS 等效，覆盖该站 ID 2 全部功率。原示例另分 90% UPS 和 10% 冷却 VFD，并包含配电等值。本试验简化了这一分拆，直接接在算例母线。未用厂商或现场故障录波校准。
- `Vcease=0.70`，`Tcease=20 ms`，`Vrecon=0.90`，`Trecon=5 s`，`Tramp=10 s`，中止和重连份额均为 1。`Lfm=0.5`，`nP=0`，`nQ=2`，`Kdroop=0`，`Tt=Tv=Tf=20 ms`，有功电流范围 0–1 pu，无功电流上下限均为 0。无功为零，不能据此评估动态无功支撑。取电中止只描述电网侧，模型中没有 UPS 电池荷电状态、服务器停机或计算任务迁移。
- 任务试验通过 `change_var` 改写 `VAR(L+1)`，即固定容量基准上的初始有功参考值。这是**本项目的研究扩展**。BUS20 参考值上调 2% 时，实测仿真端口功率由 245.10 升至 250.004 MW。停激辨识与暂降试验均未改写该变量，直接测试模型的电网反馈。

## 结果

### 电压暂降

在 2 s 对 BUS20 施加并联故障，按相同导纳配对，无线路跳闸。表中的 Mvar 为额定电压下的并联导纳规模，实际电压由网络求解。电压是 UPS 组站端瞬时最小值。转速差为 38 与 34 号机组转速之差乘以 60 Hz，以 mHz 表示。

| 故障规模与持续时间 | 步长 | UPS 最低电压 | BUS20 中止取电 | 原版峰值 | UPS 峰值 |
|---|---:|---:|:---:|---:|---:|
| 1500 Mvar，80 ms | 2 ms | 0.754 pu | 否 | 49.42 | 56.78 |
| 3500 Mvar，12 ms | 2 ms | 0.689 pu | 否 | 13.86 | 16.35 |
| 3500 Mvar，80 ms | 2 ms | 0.567 pu | 是 | 99.33 | 139.76 |
| 3500 Mvar，80 ms | 1 ms | 0.567 pu | 是 | 99.40 | 138.77 |
| 6500 Mvar，80 ms | 2 ms | 0.412 pu | 是 | 161.13 | 195.16 |

3500 Mvar、80 ms、2 ms 步长时，滤波电压在 2.038 s 跌破门槛，2.058 s 在线比例归零，电流随后衰减。3 s 时原版已恢复至 245.10 MW，UPS 组接近 0 MW。7.162 s 开始恢复，17.162 s 在线比例回到 1。BUS4、21 保持在线。12 ms 短故障中，瞬时电压也曾低于 0.70 pu，滤波电压未触发该动作。由此可见，单看电压最低点不足以判断后续功率缺口。故障期间的非线性切换不能用于推断小信号阻尼。[暂降明细](../reference/perc1/sags.csv)

### 周期性任务和合成工作负荷

对 BUS20 施加幅值 5 MW 的正弦指令，持续 20 s，20 ms 刷新。最后 10 s 用含常数项及线性趋势的正弦拟合，增益按站端实得有功幅值计算。

| 指令频率 | 原版增益 mHz/MW | UPS 增益 mHz/MW |
|---|---:|---:|
| 0.700 Hz | 0.467 | 0.466 |
| 1.020 Hz | 2.125 | 2.120 |
| 1.038 Hz | 2.065 | 2.063 |
| 1.500 Hz | 0.911 | 0.911 |

1.02 Hz 时，站端幅值 4.993 → 4.967 MW，机组转速差幅值 10.608 → 10.530 mHz，增益变化约 −0.21%。UPS 组站端相对理想指令多滞后约 7.7°。这四个频点用于复核已发现的共振区，不能精确定位峰值或证明日常任务具有持续窄带激励。[频点明细](../reference/perc1/tones.csv)

采用原项目三站任务生成器，种子 42，截取 50–90 s，首尾各 1 s 渐变并扣除加权均值，两版均每 10 ms 更新同一组指令。三站总有功标准差 44.21 → 44.14 MW，16–17 线路有功标准差 11.311 → 11.304 MW，转速差标准差 3.239 → 3.202 mHz，峰值 19.64 → 19.36 mHz。只有一段 40 s 合成序列，不能推断总体统计规律。[任务明细](../reference/perc1/workloads.csv)

### 停激后辨识阻尼

从 2 s 起向 BUS20 的 ID 3 施加 `5 × (1 − cos(2πt)) MW`，10 个周期后撤除。频率测量滤波保持 8 ms。用十机相对转速、6 个阶次和 3 个起始窗估计同一振型，取阻尼比中位数。以脉冲响应中的 1.02 Hz 振型为参考，筛选 ±0.10 Hz 内形状最接近的模式。配对试验中最小模态置信准则 MAC 大于 0.995。另对两机转速差做单模态衰减拟合，取 4 个起始窗的平均值。

| 步长 | 原版十机 | UPS 十机 | 差值，百分点 | 原版单通道 | UPS 单通道 |
|---|---:|---:|---:|---:|---:|
| 2 ms | 7.932% | 7.871% | −0.062 | 7.728% | 7.698% |
| 1 ms | 8.489% | 8.505% | +0.016 | 8.292% | 8.287% |
| 0.5 ms | 8.780% | 8.840% | +0.059 | 8.548% | 8.564% |

步长对绝对阻尼估值的影响超过模型差值。两种算法均未给出一致下降方向。各窗口的范围表示辨识敏感性，不是统计置信区间。现有结果仅支持该模态保持正阻尼，无法证明全系统所有模态稳定。另附 10 MW、0.2 s 脉冲、无扰动、改变滤波时间、频率下垂及有功电压指数的探索工况，见[模式汇总](../reference/perc1/modes.csv)、[逐次拟合](../reference/perc1/fits.csv)和[单通道复核](../reference/perc1/single_channel.csv)。

## 复现和检查

38 个工况全部通过 PSS/E 初始化检查，日志未报告网络不收敛。三站实例地址区间互不重叠，发电机初始 P/Q 相同。各站扰动前平均有功与设定值最大偏差小于 0.0011 MW，原始采样上按电压和电流反算端口有功的最大误差小于 0.000013 MW。见[检查表](../reference/perc1/quality.csv)。

### 离线复算

在项目根目录使用 Python 3.9。复算图形需微软雅黑或 Noto Sans CJK SC 等中文字体。

```powershell
python -m pip install -r requirements.txt
python perc1/evaluate.py
python -m unittest discover -s perc1 -v
python perc1/plot.py
```

[合成通道数据](../reference/perc1/simulated.npz)只包含数值和字符串。暂降保留原时间戳和故障切换两侧采样，其余工况取重复时刻的最后一点并按 100 Hz 插值。信号存为 float32。`evaluate.read(tag)` 返回时间、通道和运行信息。`P/Q/BG/EXT` 为 100 MVA 基准标幺值，`V` 为母线电压标幺值，线路有功为 MW。`relative` 为十机去均值转速，`delta` 为 38 与 34 号机之差，单位 mHz。`raw_port_err_MW` 在打包前由完整原始轨迹计算。

### 重新运行 PSS/E

需要 Windows、Git、有效的 PSS/E 35.5 授权及对应的 Python 3.9 环境。按安装位置设置 `PSSPY_PATH`。先阅读 NERC 仓库模型目录的 Legal Disclaimer。[fetch.py](fetch.py) 按固定提交获取模型并核验压缩包和 DLL 的 SHA-256，第三方文件只放在本地 `local/nerc` 中。共享机器使用同一个 `PSSE_MUTEX`，通过不加载 PSS/E 的父进程排队，仿真子进程退出后释放，每批留出 6 秒。

```powershell
python perc1/fetch.py
if ($LASTEXITCODE) { throw 'Model download failed' }
foreach ($batch in 'probe','paired','workload') {
    python resonance/queue_run.py perc1/run.py "perc1/$batch.json" > "local/p_$batch.log"
    if ($LASTEXITCODE) { throw "Failed $batch" }
}
```

在 `local/perc1/<工况名>` 中检查 `stations.dyr`、`meta.json` 和通道。对照组无需站端 DYR。复跑会覆盖同名工况。检查日志中的初始化和收敛状态后，在需要更新公开基准时执行以下命令。

```powershell
Remove-Item Env:YXX_USE_REFERENCE -ErrorAction SilentlyContinue
python perc1/evaluate.py --pack
python -m unittest discover -s perc1 -v
python perc1/plot.py
```
