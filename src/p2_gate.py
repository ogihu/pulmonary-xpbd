"""Gate for queued follow-up jobs: start only after a verified completion, never after a mere exit.

  python -m src.p2_gate --after-probes 42 --rates 240 480 960 --for p2_matched_timestep
checks that the probe chain ended normally with complete results, that the next job's inputs
match their recorded signatures, and that memory and GPU have been released. The decision and
every reason are written to gate_<job>_<utc>.json; a failure exits non-zero so the queue stops.
"""
import argparse,json,subprocess,sys
from datetime import datetime,timezone
import numpy as np
from .p2_spatial_campaign import NEW
from .p2_patient_probe import PROBES

GPU_IDLE_MIB=2600;AVAILABLE_GIB=4.


from .file_hash import sha256_file as sha


def probe_chain(patient,rates,log):
    problems=[]
    text=log.read_text(encoding='utf-8',errors='replace') if log.exists() else ''
    if not text.rstrip().splitlines() or not text.rstrip().splitlines()[-1].startswith('end'):problems.append(f'{log.name} has no end line')
    if 'stop:' in text:problems.append(f'{log.name} records a stopped chain')
    for hz in rates:
        runs=sorted(PROBES.glob(f'patient{patient:02d}_L1_dt{hz}_*'),key=lambda p:p.stat().st_mtime)
        if not runs:problems.append(f'patient {patient} {hz} Hz: no run');continue
        folder=runs[-1];report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        if report.get('state')!='passed' or report.get('passed') is not True or report.get('exit_code')!=0:
            problems.append(f'{folder.name}: state {report.get("state")} reason {report.get("reason")} exit {report.get("exit_code")}')
            continue
        try:
            with np.load(folder/'final_state.npz') as d:
                if abs(float(d['time_s'])-report['segment']['to_time_s'])>1e-12 or not (np.isfinite(d['u']).all() and np.isfinite(d['v']).all()):
                    problems.append(f'{folder.name}: final state incomplete')
        except Exception as exc:problems.append(f'{folder.name}: final_state.npz unreadable ({exc})')
    return problems


def stored_histories(patient=52):
    """Candidate, level, model and the stored 240/480/960-Hz histories agree with their recorded signatures."""
    problems=[];tag=f'patient{patient}'
    candidate=json.loads((NEW/f'{tag}_P2_candidate_validation.json').read_text(encoding='utf-8'))
    convergence_path=NEW/f'{tag}_P2_time_convergence.json';convergence=json.loads(convergence_path.read_text(encoding='utf-8'))
    level=NEW/f"{tag}_P2_level{candidate['spatial_reference_level']}.npz";model=NEW/f'{tag}_P2_reduced_candidate.npz'
    if candidate.get('passed') is not True:problems.append('candidate validation has not passed')
    if sha(model)!=candidate['model_sha256']:problems.append('model signature differs')
    if sha(level)!=candidate['source_reference_sha256']:problems.append('level signature differs')
    if convergence.get('state')!='complete' or convergence.get('passed') is not True:problems.append('time convergence not complete')
    if convergence.get('signature')!=candidate.get('time_convergence',{}).get('signature'):problems.append('time convergence signature differs from the candidate record')
    if convergence.get('source_reference_sha256')!=candidate['source_reference_sha256']:problems.append('time convergence used another level')
    for hz in (240,480,960):
        path=NEW/f'{tag}_P2_time_{hz}.npy'
        if not path.exists():problems.append(f'{path.name} missing');continue
        if path.stat().st_mtime>convergence_path.stat().st_mtime:problems.append(f'{path.name} modified after the convergence record')
        rows=np.load(path,mmap_mode='r')
        if rows.shape[0]!=convergence.get('common_times') or not np.isfinite(np.asarray(rows[-1])).all():problems.append(f'{path.name} incomplete')
    return problems


def resources(available_gib=AVAILABLE_GIB,gpu_idle_mib=GPU_IDLE_MIB):
    problems=[];info={}
    script=("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'src\\.p2_|p2_candidate' -and "
        "$_.CommandLine -notmatch 'p2_gate' } | Measure-Object | Select-Object -ExpandProperty Count;"
        "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes")
    out=subprocess.run(['powershell','-NoProfile','-Command',script],capture_output=True,text=True).stdout.split()
    info['other_p2_python_processes']=int(out[0]);info['available_GiB']=int(out[1])/1024
    if info['other_p2_python_processes']:problems.append(f"{info['other_p2_python_processes']} p2 python process(es) still alive")
    if info['available_GiB']<available_gib:problems.append(f"available memory {info['available_GiB']:.1f} GiB < {available_gib}")
    try:
        gpu=float(subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()[0])
        info['gpu_used_MiB']=gpu
        if gpu>gpu_idle_mib:problems.append(f'GPU memory {gpu:.0f} MiB not released (> {gpu_idle_mib})')
    except Exception as exc:problems.append(f'GPU query failed ({exc})')
    return problems,info


def main():
    p=argparse.ArgumentParser();p.add_argument('--for',dest='job',required=True)
    p.add_argument('--after-probes',type=int);p.add_argument('--rates',type=int,nargs='*',default=[240,480,960]);p.add_argument('--chain-log')
    p.add_argument('--needs-stored-histories',type=int);p.add_argument('--available-gib',type=float,default=AVAILABLE_GIB)
    p.add_argument('--wait-resources-seconds',type=float,default=600)
    a=p.parse_args();record={'job':a.job,'utc':datetime.now(timezone.utc).isoformat(),'checks':{}}
    if a.after_probes is not None:
        log=PROBES/(a.chain_log or f'probe_chain_p{a.after_probes}_retry.log')
        record['checks']['previous_job_completed']=probe_chain(a.after_probes,a.rates,log)
    if a.needs_stored_histories is not None:record['checks']['input_signatures']=stored_histories(a.needs_stored_histories)
    import time
    deadline=time.monotonic()+a.wait_resources_seconds
    while True:
        problems,info=resources(a.available_gib)
        if not problems or any(record['checks'].values()) or time.monotonic()>deadline:break
        time.sleep(30)
    record['checks']['resources']=problems;record['resources']=info
    record['passed']=not any(record['checks'].values())
    folder=NEW/'gates';folder.mkdir(exist_ok=True)
    path=folder/f"gate_{a.job}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record),flush=True)
    return 0 if record['passed'] else 1


if __name__=='__main__':sys.exit(main())
