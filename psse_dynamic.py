from __future__ import with_statement               #<- it must be first declaration
import os
import sys

f_null = open(os.devnull, 'w')
old_stdout = sys.stdout
sys.stdout = f_null

os.environ['KMP_DUPLICATE_LIB_OK']='True'
version=35

if version==35:
    PSSPY_PATH = r"D:\Program Files\PTI\PSSE35\35.5\PSSPY39"
    sys.path.append(PSSPY_PATH)
    os.environ['PATH'] += ';' + PSSPY_PATH
    import psse35

elif version==36:
    PSSPY_PATH = r"D:\Program Files\PTI\PSSE36\36.2\PSSPY312"
    sys.path.append(PSSPY_PATH)
    os.environ['PATH'] += ';' + PSSPY_PATH
    import psse36


import psspy,redirect
import dyntools

sys.stdout = old_stdout
f_null.close()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

# Import PSS/E default
_i = psspy.getdefaultint()
_f = psspy.getdefaultreal()
_s = psspy.getdefaultchar()
INJECT_LOAD_ID = '2 '
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CASE_PATH = os.path.join(SCRIPT_DIR, 'Cases', 'IEEE39') + os.sep
redirect.psse2py()
def load_datacenter_load_signal(file_path,
                                sheet_name=0,
                                column='signal001'):
    """
    返回
    ----
    load_signal : ndarray, shape (n, 1)
        行 = 时间步，列 = 通道（单通道）
        与循环里 dc_load_sg[n-1, j] 的索引方式一致。
    """
    df = pd.read_csv(file_path, encoding='utf-8-sig')
    df.columns = [str(c).strip() for c in df.columns]

    if column not in df.columns:
        raise KeyError(f"未找到列 '{column}'，实际列为: {list(df.columns)}")

    load = pd.to_numeric(df[column], errors='coerce')
    load = load.interpolate(limit_direction='both').bfill().ffill()

    # 形状改为 (n, 1)：时间在前，通道在后
    load_signal = load.to_numpy(dtype=float).reshape(-1, 1)
    return load_signal


def generate_ambient_signals(amplitude, frequency_sampling, length, size,cutoff_frequency):
    while True:
        y=np.random.uniform(-amplitude,amplitude,[length*100,size])  # 随机生成一个发电机的扰动
        y_final = np.zeros((length, size))  # 初始化最终结果数组
        nyq=frequency_sampling/2#奈奎斯特频率
        normal_cutoff=cutoff_frequency/nyq#归一化截止频率
        b, a = butter(5, normal_cutoff, btype='low', analog=False)  # 5阶低通滤波器
        y_filt = filtfilt(b, a, y, axis=0)  # 对每一列进行滤波
        for i in range(size):
            flag=0
            for j in range(length*99):
                if abs(y_filt[j,i]) < 0.01:
                    flag=1
                    y_final[:,i] = y_filt[j:j+length,i]
                    break
        if flag==1:
            break
    return y_final

# ============================================================
#  AI 数据中心负荷模型
#  说明：
#   - 三个数据中心母线默认 [4, 12, 15]，额定 200/225/250 MW
#   - 母线 15 为参考站，相位独立演化；其他站每次参考站换相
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
        bus_ids=(4, 12, 15),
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
        bus_ids=(4, 12, 15),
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


def run_psse_simulation(simulation_type, study, type_option=4, ambient_cutoff_frequency=1, filter_cutoff_frequency=5,ambient_magnitude=500,case_path=DEFAULT_CASE_PATH, time_step=0.002, total_time=40,ld_con_chng_buses=[],ld_con_chng_indexes=[],ld_con_chng_values=[],
                        step_bus=24, step_value=0.0, ambient_amp=0.0,perturbation_delay=0.0, dc_signal_mode='ai',   # 'ai' | 'baseline' | 'csv'
                        dc_bus_ids=(4, 20, 21)):
    #ld_con_chng_buses:要修改的负荷模型所在节点号列表
    #ld_con_chng_indexes:要修改的负荷模型参数索引列表
    #ld_con_chng_values:要修改的负荷模型参数值列表
    #type:'ambient', 'load_change', 'fault'，后面两个需要给节点号
    # 加载案例文件
    sav_file = case_path+'%s.sav'%study  # 替换为你的案例文件路径
    cnv_file = case_path+'%s_cnv.sav'%study
    dyr_file = case_path+'%s.dyr'%study  # 替换为你的动态模型文件
    dyradd  = case_path+'ieee39_RE_ieee39_RE_motorD_Stall_enabled.dyr'
    snp_file = case_path+'%s_%s.snp'%(study,study)
    log_file = case_path+'%s.log'%study  # 日志文件
    sys.stdout = open(log_file, 'w')  # 重定向输出到日志
    
    busid=[3,4,15,20,21,24,25,27,28]

    psspy.psseinit(20000)
    
    psspy.case(sav_file)
    if simulation_type == 'ambient':
        for bus in dc_bus_ids:
            ierr, _ = psspy.loddt2(bus, INJECT_LOAD_ID, 'MVA', 'ACT')
            if ierr == 0:
                raise ValueError(
                    f"Load ID {INJECT_LOAD_ID!r} already exists at bus {bus}; "
                    "refusing to overwrite it."
                )
            ierr = psspy.load_data_6(
                bus,
                INJECT_LOAD_ID,
                [1, _i, _i, _i, 1, _i, _i],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
            if ierr != 0:
                raise RuntimeError(
                    f"Could not create zero-valued load {INJECT_LOAD_ID!r} "
                    f"at bus {bus} (PSS/E ierr={ierr})."
                )

    psspy.solution_parameters_3([_i,100,_i],
                                [_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f])  
    # -------------------------------------------------------------------------
    # 2: convert case and create snp file
    #    
    # -------------------------------------------------------------------------
    #** convert loads and create converted case
    psspy.conl(_i,_i,1,[0,_i],[_f,_f,_f,_f])
    psspy.bsys(sid=1,numbus=len(busid)+2,buses=busid+[12, 39])#39节点是平衡节点
    psspy.conl(1,0,2,[_i,_i],[ 50.0, 50.0,0.0, 50.0])
    psspy.conl(1,1,2,[_i,_i],[ 50.0, 50.0,0.0, 50.0])
    psspy.conl(_i,_i,3,[_i,_i],[_f,_f,_f,_f])   
    psspy.fdns([1,0,1,1,1,0,99,0])
    #convert gens
    psspy.cong()
    psspy.ordr(0)
    psspy.fact()
    psspy.tysl(0)
    psspy.tysl(0)
    psspy.save(cnv_file)
    psspy.dyre_new([1,1,1,1],dyr_file,
                    os.path.join(SCRIPT_DIR, "conec.for"),
                    os.path.join(SCRIPT_DIR, "conet.for"),"")  
    #** Save snapshot for dynamics
    psspy.snap([-1,-1,-1,-1,-1],snp_file)

    if dyradd:
    #** Read in-lib DYRE records
        psspy.dyre_add([_i,_i,_i,_i],dyradd,'','')

    # 修改负荷模型参数
    for i in range(len(ld_con_chng_buses)):
        if simulation_type == 'ambient' and ld_con_chng_buses[i] in dc_bus_ids:
            continue
        for j in range(len(ld_con_chng_indexes[i])):
            if ld_con_chng_values[i][j]!=-1:
                ierr=psspy.change_ldmod_con(ld_con_chng_buses[i], '1', 'CMLDBLU2', ld_con_chng_indexes[i][j], ld_con_chng_values[i][j])

    # 加载动态模型文件  
    para_name=['pa','pb','pc','ra','xa','x1a','tda','ha','rb','xb','x1b','tdb','hb','rc','xc','x1c','tdc','hc']
    para_index=[18,19,20,39,40,41,43,45,59,60,61,63,65,79,80,81,83,85]
    bus_para=[]
    for bus in busid:
        ival=psspy.lmodind(bus,'1','CHARAC','CON')[1]
        para_value=[]
        for i in range(len(para_index)):
            para_value.append(psspy.dsrval('CON',ival+para_index[i])[1])    
        bus_para.append(para_value)
    d_para=pd.DataFrame(data=bus_para,columns=para_name,index=busid)
    
    # 设置仿真参数
    
    ierr=psspy.dynamics_solution_param_2([99,_i,_i,_i,_i,_i,_i,_i],
                                  [1.0,_f,time_step, time_step*4,_f,_f,_f,_f])
    
    # 监控母线电压 (类型=1, 子类型=3)
    ierr = psspy.chsb(sid=1, all=0, status = [-1, -1, -1, 1, 14, 0])#14：子系统1母线电压和相角
    ierr = psspy.chsb(sid=1, all=0, status = [-1, -1, -1, 1, 25, 0])#14：子系统1有功负荷
    ierr = psspy.chsb(sid=1, all=0, status = [-1, -1, -1, 1, 26, 0])#14：子系统1无功负荷
    monitored_buses = [2, 14, 16, 17, 22]
    ierr = psspy.bsys(
        sid=2, numbus=len(monitored_buses), buses=monitored_buses)
    if ierr != 0:
        raise RuntimeError(
            f"Could not create voltage-monitoring subsystem "
            f"(PSS/E ierr={ierr})."
        )
    ierr = psspy.chsb(sid=2, all=0, status=[-1, -1, -1, 1, 14, 0])
    if ierr != 0:
        raise RuntimeError(
            f"Could not create additional voltage channels "
            f"(PSS/E ierr={ierr})."
        )
    monitored_lines = [(16, 17), (16, 19), (17, 18), (2, 3), (3, 4), (4, 14), (21, 22)]
    for from_bus, to_bus in monitored_lines:
        # STATUS(1..5) = 起始通道, 起始VAR, 起始ICON, 首端母线, 末端母线
        # 前三项用 -1 表示自动分配下一可用索引，母线号必须放在第 4、5 位
        ierr = psspy.branch_p_and_q_channel(
            [-1, -1, -1, from_bus, to_bus], '1')
        if ierr != 0:
            raise RuntimeError(
                f"Could not create P/Q channels for line "
                f"{from_bus}-{to_bus}, circuit 1 (PSS/E ierr={ierr})."
            )
    if simulation_type == 'ambient':
        for bus in dc_bus_ids:
            ierr = psspy.load_array_channel(
                status=[-1, 1, bus],
                id=INJECT_LOAD_ID,
                ident=f'BUS{bus} INJECT PLOAD',
            )
            if ierr != 0:
                raise RuntimeError(
                    f"Could not create injected-load P channel for bus {bus} "
                    f"(PSS/E ierr={ierr})."
                )
    #监控负荷功率等信息，[3,15,24]的初始var：137,283,429
    start_var=[]
    start_state=[]
    for bus in busid:
        start_var.append(psspy.lmodind(bus, '1','CHARAC','VAR')[1])
        start_state.append(psspy.lmodind(bus, '1','CHARAC','STATE')[1])
    #idx=[15,16]+list(range(25,29))+list(range(31,39))
    #ident=['UD','UQ','S P','S Q','E P','E Q','MA P','MA Q','MB P','MB Q','MC P','MC Q','MD P','MD Q']
    if dyradd:
        ori_idx_var=[0,15,16,29,30,31,32,33,34,35,36,37,38,71,72,73,74,75,76,79,80,87,88,89,90,91,92,95,96,103,104,105,106,107,108,111,112,25,26]
        ori_ident_var=['load MVA','UD','UQ','load bus v','low side bus v','MA P','MA Q','MB P','MB Q','MC P','MC Q',
                       'MD P','MD Q','MA Tele','MA Speed Deviation','MA init load torque','MA Id','MA Iq','MA I','MA MVA','MA TL',
                       'MB Tele','MB Speed Deviation','MB init load torque','MB Id','MB Iq','MB I','MB MVA','MB TL','MC Tele','MC Speed Deviation',
                       'MC init load torque','MC Id','MC Iq','MC I','MC MVA','MC TL','S P','S Q']
        var_indices=(0,1,2,5,6,7,8,9,10,15,16,17,19,20,21,23,24,25,27,28,29,31,32,33,35,36,37,38)
        #var_indices=range(len(ori_idx_var))
        idx_var=[ori_idx_var[index] for index in var_indices]
        ident_var=[ori_ident_var[index] for index in var_indices]
        ori_idx_state=[0,1,4,5,6,7,10,11,12,13,16,17]
        ori_ident_state=['MA Eq1','MA Ed1','MA speed deviation','MA angle deviation','MB Eq1','MB Ed1','MB speed deviation','MB angle deviation','MC Eq1','MC Ed1','MC speed deviation','MC angle deviation']
        state_indices=(0,1,2,4,5,6,8,9,10)
        idx_state=[ori_idx_state[index] for index in state_indices]
        ident_state=[ori_ident_state[index] for index in state_indices]
        for i in range(len(busid)):
        #for i in [0]:
            for j in range(len(idx_var)):
                ierr=psspy.var_channel(status=[-1,start_var[i]+idx_var[j]],ident='Bus%d %s'%(busid[i],ident_var[j]))
            for j in range(len(idx_state)):
                ierr=psspy.state_channel(status=[-1,start_state[i]+idx_state[j]],ident='Bus%d %s'%(busid[i],ident_state[j]))

    outfile = case_path+'%s.out'%study  # 输出文件名

    ierr = psspy.strt_2([0,1],outfile)  # 初始化动态模型

    #load buses: [3, 4, 7, 8, 12, 15, 16, 18, 20, 21, 23, 24, 25, 26, 27, 28, 29]   

    if simulation_type == 'ambient':
        ambient_time_step = 0.01  # 100 Hz 输入更新，覆盖最高 30 Hz 分析频带
        load_change_buses = list(dc_bus_ids)
        n_steps = int(round(total_time / ambient_time_step))

        # 按模式选择数据中心负荷信号源（形状统一为 (n_steps, n_sites)，单位 MW）
        if dc_signal_mode == 'ai':
            dc_load_sg = generate_ai_datacenter_signal(
                n_steps, ambient_time_step, bus_ids=load_change_buses)
        elif dc_signal_mode == 'baseline':
            dc_load_sg = generate_baseline_signal(
                n_steps, ambient_time_step, bus_ids=load_change_buses)
        else:  # 保留原 CSV 方式
            BASE_DIR = os.path.dirname(os.path.abspath(__file__))
            dc_load_signal_file = os.path.join(BASE_DIR, "dc_load_signal001.csv")
            dc_load_sg = load_datacenter_load_signal(
                dc_load_signal_file, column='signal001')

        # 逐时间步施加负荷，驱动动态仿真
        for n in range(1, n_steps + 1):
            t = n * ambient_time_step
            if t > 1:
                # 对每个扰动母线分别施加扰动
                for j, bus in enumerate(load_change_buses):
                    # 读取当前负荷（初始值）
                    ierr, cmpval = psspy.loddt2(bus, INJECT_LOAD_ID, 'MVA', 'ACT')
                    P0 = cmpval.real

                    # 施加扰动：dc_load_sg 的第 n-1 行、第 j 列
                    ierr = psspy.load_chng_6(
                        bus, INJECT_LOAD_ID, [],
                        [dc_load_sg[n-1, j], _f, _f, _f, _f, _f, _f, _f]
                    )
                    if ierr != 0:
                        raise RuntimeError(
                            f"Could not update load {INJECT_LOAD_ID!r} "
                            f"at bus {bus} (PSS/E ierr={ierr})."
                        )

                    # 读取改变后的负荷
                    P1 = psspy.loddt2(bus, INJECT_LOAD_ID, 'MVA', 'ACT')[1].real

                    sys.stdout = sys.__stdout__
                    print(f"At time {t:.2f}s, bus {bus} load changed "
                        f"from {P0:.2f} MW to {P1:.2f} MW")
                    sys.stdout = open(log_file, 'w')  # 重定向输出到日志
            # 运行到当前时刻
            ierr = psspy.run(0, t, 0, 0, 0)
 
    elif simulation_type=='load_change':
        total_time = 10  # 总仿真时间 (秒)
        
        ierr = psspy.run(0, 0.1, 0, 0, 0)    
        ierr = psspy.load_chng_6(type_option[0], '1 ', [], [type_option[1], _f, _f, _f, _f, _f, _f, _f])   #0:节点数
        ierr = psspy.run(0, total_time, 0, 0, 0)    

    sys.stdout.close()                # ordinary file object

    chnfobj=dyntools.CHNF(outfile)
    short_title, chanid, chandata=chnfobj.get_data()    

    data_ori=np.zeros((len(chandata['time']), len(chanid)))  # 初始化数据数组
    data_no_filt=np.zeros((len(chandata['time']), len(chanid)))  # 初始化数据数组

    for i in list(chanid.keys()):#把结果数据转化为numpy数组
        if i=='time':
            data_ori[:,0] = chandata['time']
        else:
            data_ori[:, i] = chandata[i]

    

    # 关闭 PSSE
    psspy.pssehalt_2()

    j=0
    n=0
    while j<len(chandata['time'])-1:  # 找到时间点重复的位置,取变化后的数值
        if (abs(data_ori[j,0]-data_ori[j+1,0])<1e-5):
            data_no_filt[n,:] = data_ori[j+1,:]
            j+=2
        else:
            data_no_filt[n,:] = data_ori[j,:]
            j+=1
        n+=1
    data_no_filt[n,:] = data_ori[j,:]
    data_ori=data_no_filt[0:n+1,:]
    j=0
    n=0
    while True:  # 找到时间点重复的位置,取变化后的数值
        if j>=len(data_ori[:,0])-1:
            break
        if data_ori[j+1,0]>=n*time_step:
            data_no_filt[n,:] = data_ori[j,:]
            data_no_filt[n,0] = n*time_step
            n+=1
        j+=1
    
    data_no_filt=data_no_filt[0:n,:]
    data_filt=np.zeros(np.shape(data_no_filt))

    nyq=1/time_step/2#奈奎斯特频率
    normal_cutoff=filter_cutoff_frequency/nyq#归一化截止频率
    b, a = butter(5, normal_cutoff, btype='low', analog=False)  # 5阶低通滤波器
    data_filt = filtfilt(b, a, data_no_filt, axis=0)  # 对每一列进行滤波

    data_filt[:,0]=data_no_filt[:,0]
    data_downsampled=data_filt[::5,:]  # 每隔5行取一个数据点
    df=pd.DataFrame(data_downsampled, columns=list(chanid.values()))    
    ma_amp,mb_amp,mc_amp=[],[],[]
    for bus in busid:
        ma_amp.append(df['BUS%d MA MVA'%bus][0]/100)
        mb_amp.append(df['BUS%d MB MVA'%bus][0]/100)
        mc_amp.append(df['BUS%d MC MVA'%bus][0]/100)
    d_para.insert(d_para.shape[1],'mva',ma_amp)
    d_para.insert(d_para.shape[1],'mvb',mb_amp)
    d_para.insert(d_para.shape[1],'mvc',mc_amp)
    #生成负荷模型参数库    

    #print(chanid)
    sys.stdout = sys.__stdout__
    print(chanid)

    return df,d_para