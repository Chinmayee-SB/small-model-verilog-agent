import os
import time
from pathlib import Path
from threading import Thread
from eval_Verilog_eval_v2 import run_one_by_task_id
from eval_RTLLM import check_syntax, check_correctness
from eval_RealBench import evalTaskRealbench

def exec_shell(cmd_str, timeout=8):
    def run_shell_func(sh):
        os.system(sh)
    start_time = time.time()
    t = Thread(target=run_shell_func, args=(cmd_str,), daemon=False)
    t.start()
    while 1:
        now = time.time()
        if now - start_time >= timeout:
            if not t.is_alive():
                return 1
            else:
                return 0
        if not t.is_alive():
            return 1
        time.sleep(1)

# given a RTL_code, evaluate it's syntax & function
def evalTaskRtllm(design, result_code_path, code):
    syn_success, func_success = 0,0
    syn_res, syn_log = check_syntax(result_code_path, design, code)
    if syn_res == 'Pass':
        syn_success = 1
        func_res= check_correctness(result_code_path, design, code)
        func_log = func_res['compile_log']
        if func_res['result'] == 'Passed':
            func_success = 1
    else:
        func_log = 'Failed'
    print(f"Syn_success: {syn_success}, Func_success: {func_success}, {syn_log}, {func_log}")
    return syn_success, func_success, syn_log, func_log


def evalTaskVerilogeval(design, result_code_path, code):
    print('start simulation')
    res = run_one_by_task_id('verilogEval',design, result_code_path, code, skip_interface_check=True)
    print(res)
    return int(res.syntax_pass), int(res.functional_pass), res.compile_log, res.sim_log

def evalTaskRtllm2Wave(design, result_code_path, code):
    print('start simulation')
    res = run_one_by_task_id(
        'RTLLM',
        design,
        result_code_path,
        code,
        benchmark_dir=Path('data') / 'RTLLM_V2_WAVE',
        skip_interface_check=True,
        include_reference=True,
    )
    print(res)
    return int(res.syntax_pass), int(res.functional_pass), res.compile_log, res.sim_log


def evalTaskRtllm2(design, result_code_path, code):
    """Backward-compatible alias for iterative waveform evaluation."""

    return evalTaskRtllm2Wave(design, result_code_path, code)


def evalTaskVdbDevWave(design, result_code_path, code, benchmark='VDB_DEV'):
    """Phase 3 VerilogDB dev/build sets: differential testbench with the reference."""
    res = run_one_by_task_id(
        'RTLLM',
        design,
        result_code_path,
        code,
        benchmark_dir=Path('data') / f'{benchmark}_WAVE',
        skip_interface_check=True,
        include_reference=True,
    )
    return int(res.syntax_pass), int(res.functional_pass), res.compile_log, res.sim_log


def evalTaskRtllm2Final(design, result_code_path, code):
    res = run_one_by_task_id(
        'RTLLM',
        design,
        result_code_path,
        code,
        benchmark_dir=Path('data') / 'RTLLM_v2',
        skip_interface_check=True,
        include_reference=False,
    )
    return int(res.syntax_pass), int(res.functional_pass), res.compile_log, res.sim_log

def evalTaskRealbenchModule(design, result_code_path, code):
    return evalTaskRealbench(design, result_code_path, code, task_level="module")

def evalTaskRealbenchSystem(design, result_code_path, code):
    return evalTaskRealbench(design, result_code_path, code, task_level="system")




if __name__ == "__main__":
    # path = 'data/m2014_q4i.v'
    # design = 'm2014_q4i'
    # syn_sucess, func_success = evalTaskVerilogeval(design,path)
    path = 'gpt-4o-mini/0516_175356/multi_pipe_8bit.v'
    with open(path,'r') as f:
        code = f.read()
    design = 'multi_pipe_8bit'
    syn_sucess, func_success, syn_log, func_log = evalTaskRtllm(design, path, code)
    #syn_sucess, func_success, log, f_log = evalTaskVerilogeval(design, path, code)
    #syn_sucess, func_success, log, f_log = evalTaskRtllm2(design, path, code)
    print(syn_sucess,func_success)

