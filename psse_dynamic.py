import os
import sys
from contextlib import redirect_stdout
from functools import wraps
from inspect import signature

import numpy as np
import pandas as pd
from load_signals import generate_ai_datacenter_signal, generate_baseline_signal, replay
from scipy.signal import butter, sosfiltfilt

PSSPY_PATH = os.environ.get("PSSPY_PATH", r"D:\Program Files\PTI\PSSE35\35.5\PSSPY39")
sys.path.append(PSSPY_PATH)
os.environ["PATH"] += os.pathsep + PSSPY_PATH
import psse35
import psspy
import redirect
import dyntools

# Import PSS/E default
_i = psspy.getdefaultint()
_f = psspy.getdefaultreal()
_s = psspy.getdefaultchar()
INJECT_LOAD_ID = '2 '
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CASE_PATH = os.path.join(SCRIPT_DIR, 'Cases', 'IEEE39') + os.sep
redirect.psse2py()

DEFAULT_CASE_PATH = os.environ.get("PSSE_CASE_DIR", DEFAULT_CASE_PATH)


def check(ierr, action):
    if isinstance(ierr, tuple):
        ierr = ierr[0]
    if ierr:
        raise RuntimeError(f"{action} failed (PSS/E ierr={ierr})")


def logged_run(func):
    @wraps(func)
    def run(*args, **kwargs):
        params = signature(func).bind(*args, **kwargs)
        params.apply_defaults()
        case = os.path.join(os.fspath(params.arguments["case_path"]), "")
        params.arguments["case_path"] = case
        log = os.path.join(case, params.arguments["study"] + ".log")
        with open(log, "w", encoding="utf8") as stream, redirect_stdout(stream):
            check(psspy.psseinit(20000), "psseinit")
            try:
                return func(*params.args, **params.kwargs)
            finally:
                psspy.pssehalt_2()
    return run


@logged_run
def run_psse_simulation(simulation_type, study, type_option=4, ambient_cutoff_frequency=1, filter_cutoff_frequency=5,ambient_magnitude=500,case_path=DEFAULT_CASE_PATH, time_step=0.002, total_time=40,ld_con_chng_buses=[],ld_con_chng_indexes=[],ld_con_chng_values=[],
                        step_bus=24, step_value=0.0, ambient_amp=0.0,perturbation_delay=0.0, dc_signal_mode='ai',   # 'ai' | 'baseline' | 'csv'
                        dc_bus_ids=(4, 20, 21), csv_path=None, seed=42, p_sync=0.4):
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
    if simulation_type not in ("ambient", "load_change"):
        raise ValueError("Expected ambient or load_change")
    if not 0 < filter_cutoff_frequency < 0.1 / time_step:
        raise ValueError("Cutoff must be below the downsampled Nyquist frequency")
    if simulation_type == "ambient":
        ambient_time_step = 0.01
        load_change_buses = list(dc_bus_ids)
        n_steps = int(round(total_time / ambient_time_step))
        if dc_signal_mode == "csv":
            dc_load_sg = replay(csv_path or os.path.join(SCRIPT_DIR, "dc_load_signal.csv"),
                                n_steps, ambient_time_step, len(dc_bus_ids))
        elif dc_signal_mode == "ai":
            dc_load_sg = generate_ai_datacenter_signal(
                n_steps, ambient_time_step, bus_ids=dc_bus_ids, p_sync=p_sync, seed=seed)
        elif dc_signal_mode == "baseline":
            dc_load_sg = generate_baseline_signal(
                n_steps, ambient_time_step, bus_ids=dc_bus_ids, seed=seed)
        else:
            raise ValueError("Expected ai, baseline or csv")

    busid=[3,4,15,20,21,24,25,27,28]



    check(psspy.case(sav_file), "case")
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

    check(psspy.solution_parameters_3([_i,100,_i],
                                [_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f,_f]), "solution_parameters_3")
    # -------------------------------------------------------------------------
    # 2: convert case and create snp file
    #
    # -------------------------------------------------------------------------
    #** convert loads and create converted case
    check(psspy.conl(_i,_i,1,[0,_i],[_f,_f,_f,_f]), "conl")
    psspy.bsys(sid=1,numbus=len(busid)+2,buses=busid+[12, 39])#39节点是平衡节点
    check(psspy.conl(1,0,2,[_i,_i],[ 50.0, 50.0,0.0, 50.0]), "conl")
    check(psspy.conl(1,1,2,[_i,_i],[ 50.0, 50.0,0.0, 50.0]), "conl")
    check(psspy.conl(_i,_i,3,[_i,_i],[_f,_f,_f,_f]), "conl")
    check(psspy.fdns([1,0,1,1,1,0,99,0]), "fdns")
    #convert gens
    check(psspy.cong(), "cong")
    check(psspy.ordr(0), "ordr")
    check(psspy.fact(), "fact")
    check(psspy.tysl(0), "tysl")
    check(psspy.tysl(0), "tysl")
    check(psspy.save(cnv_file), "save")
    check(psspy.dyre_new([1,1,1,1],dyr_file,
                    os.path.join(case_path, "conec.for"),
                    os.path.join(case_path, "conet.for"),""), "dyre_new")
    #** Save snapshot for dynamics
    check(psspy.snap([-1,-1,-1,-1,-1],snp_file), "snap")

    if dyradd:
    #** Read in-lib DYRE records
        check(psspy.dyre_add([_i,_i,_i,_i],dyradd,'',''), "dyre_add")

    # 修改负荷模型参数
    for i in range(len(ld_con_chng_buses)):
        if simulation_type == 'ambient' and ld_con_chng_buses[i] in dc_bus_ids:
            continue
        for j in range(len(ld_con_chng_indexes[i])):
            if ld_con_chng_values[i][j]!=-1:
                check(psspy.change_ldmod_con(ld_con_chng_buses[i], '1', 'CMLDBLU2', ld_con_chng_indexes[i][j], ld_con_chng_values[i][j]), "change_ldmod_con")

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

    check(psspy.dynamics_solution_param_2([99,_i,_i,_i,_i,_i,_i,_i],
                                  [1.0,_f,time_step, time_step*4,_f,_f,_f,_f]), "dynamics_solution_param_2")

    # 监控母线电压 (类型=1, 子类型=3)
    ierr = psspy.chsb(sid=1, all=0, status = [-1, -1, -1, 1, 14, 0])#14：子系统1母线电压和相角
    check(ierr, "channel or load change")
    ierr = psspy.chsb(sid=1, all=0, status = [-1, -1, -1, 1, 25, 0])#14：子系统1有功负荷
    check(ierr, "channel or load change")
    ierr = psspy.chsb(sid=1, all=0, status = [-1, -1, -1, 1, 26, 0])#14：子系统1无功负荷
    check(ierr, "channel or load change")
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
                check(psspy.var_channel(status=[-1,start_var[i]+idx_var[j]],ident='Bus%d %s'%(busid[i],ident_var[j])), "var_channel")
            for j in range(len(idx_state)):
                check(psspy.state_channel(status=[-1,start_state[i]+idx_state[j]],ident='Bus%d %s'%(busid[i],ident_state[j])), "state_channel")

    outfile = case_path+'%s.out'%study  # 输出文件名

    check(psspy.strt_2([0,1],outfile), "strt_2")

    #load buses: [3, 4, 7, 8, 12, 15, 16, 18, 20, 21, 23, 24, 25, 26, 27, 28, 29]

    if simulation_type == 'ambient':
        # 逐时间步施加负荷，驱动动态仿真
        for n in range(1, n_steps + 1):
            t = n * ambient_time_step
            if t > 1:
                # 对每个扰动母线分别施加扰动
                for j, bus in enumerate(load_change_buses):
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

            # 运行到当前时刻
            check(psspy.run(0, t, 0, 0, 0), "run")

    elif simulation_type=='load_change':


        check(psspy.run(0, 0.1, 0, 0, 0), "run")
        ierr = psspy.load_chng_6(type_option[0], '1 ', [], [type_option[1], _f, _f, _f, _f, _f, _f, _f])   #0:节点数
        check(ierr, "channel or load change")
        check(psspy.run(0, total_time, 0, 0, 0), "run")



    chnfobj=dyntools.CHNF(outfile)
    short_title, chanid, chandata=chnfobj.get_data()

    # Repeated times are pre/post-event samples. Keep the last sample.
    t = np.asarray(chandata["time"], dtype=float)
    if np.any(np.diff(t) < 0) or t[-1] < total_time - time_step:
        raise RuntimeError(f"Unexpected simulation time axis, end={t[-1]}")
    keep = np.r_[np.diff(t) > 1e-5, True]
    grid = np.arange(round(total_time / time_step) + 1) * time_step
    times = t[keep]
    sos = butter(5, filter_cutoff_frequency, fs=1/time_step, output="sos")
    # Process in blocks to limit peak memory on a 200 s run.
    channels = [i for i in chanid if i != "time"]
    output = np.empty((len(grid[::5]), len(channels) + 1))
    output[:, 0] = grid[::5]
    for offset in range(0, len(channels), 16):
        keys = channels[offset:offset + 16]
        data = np.column_stack([
            np.interp(grid, times, np.asarray(chandata[i])[keep]) for i in keys])
        output[:, offset + 1:offset + 1 + len(keys)] = sosfiltfilt(
            sos, data, axis=0)[::5]
    df = pd.DataFrame(output, columns=[chanid["time"]] + [chanid[i] for i in channels])
    ma_amp,mb_amp,mc_amp=[],[],[]
    for bus in busid:
        ma_amp.append(df['BUS%d MA MVA'%bus][0]/100)
        mb_amp.append(df['BUS%d MB MVA'%bus][0]/100)
        mc_amp.append(df['BUS%d MC MVA'%bus][0]/100)
    d_para.insert(d_para.shape[1],'mva',ma_amp)
    d_para.insert(d_para.shape[1],'mvb',mb_amp)
    d_para.insert(d_para.shape[1],'mvc',mc_amp)
    #生成负荷模型参数库

    return df, d_para
