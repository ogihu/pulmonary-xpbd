"""Real wall-clock player profiling; never simulate a long-run receipt."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,time
from .project import OUT,SOURCE,TARGET,editor_path,assets


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=9)
    p.add_argument('--seconds',type=float,default=1200);p.add_argument('--warmup',type=float,default=60)
    p.add_argument('--tag');p.add_argument('--build',action='store_true');p.add_argument('--condition',default='background_FEM_campaign')
    p.add_argument('--candidate-hz',type=int,choices=(480,960),help='Profiling-only candidate; does not change the default or its accuracy certificate')
    a=p.parse_args();tag=a.tag or f'patient{a.patient:02d}_{int(a.seconds)}s';name=f'PatientNonlinear_{a.patient:02d}.bytes'
    if not 0<=a.warmup<a.seconds:raise ValueError('Warmup must be shorter than actual run')
    if a.candidate_hz and not a.tag:raise ValueError('Time-step candidate needs a separate explicit output tag')
    for source,destination in assets():destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
    source_hashes={str(path.relative_to(TARGET)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((TARGET/'Assets'/'Scripts').glob('*.cs'))}
    code_receipt_path=OUT/'player_code_receipt.json'
    if a.build:
        subprocess.run([str(editor_path()),'-batchmode','-nographics','-quit','-projectPath',str(TARGET),
            '-executeMethod','BuildResearchPlayer.Run','-logFile',str(OUT/'patient_profile_build.log')],check=True)
    exe=TARGET/'Build'/'PulmonaryResearch.exe';deployed=TARGET/'Build'/'PulmonaryResearch_Data'/'StreamingAssets'/'Models'
    assembly=TARGET/'Build'/'PulmonaryResearch_Data'/'Managed'/'Assembly-CSharp.dll'
    actual_code={'source_sha256':source_hashes,'assembly_sha256':hashlib.sha256(assembly.read_bytes()).hexdigest(),'exe_sha256':hashlib.sha256(exe.read_bytes()).hexdigest()}
    if a.build:code_receipt_path.write_text(json.dumps(actual_code,indent=2),encoding='utf-8')
    elif not code_receipt_path.exists() or json.loads(code_receipt_path.read_text(encoding='utf-8'))!=actual_code:
        raise RuntimeError('Player build is missing or stale; rerun with --build')
    # The player contains exactly the published bytes, including the geometry sidecar.
    for filename in (name,name.replace('.bytes','.health.bytes')):
        shutil.copy2(SOURCE/'Models'/filename,deployed/filename)
    fingerprint=hashlib.sha256()
    for path in [exe,assembly,*sorted((TARGET/'Assets'/'Scripts').glob('*.cs')),deployed/name,deployed/name.replace('.bytes','.health.bytes')]:
        fingerprint.update(path.name.encode());fingerprint.update(path.read_bytes())
    if a.candidate_hz:fingerprint.update(f'candidate-hz:{a.candidate_hz}'.encode())
    signature=fingerprint.hexdigest();result_path=OUT/(tag+'.json');result_path.unlink(missing_ok=True)
    manifest={'state':'running','patient_id':a.patient,'requested_actual_wall_seconds':a.seconds,'warmup_seconds':a.warmup,
              'input_sha256':signature,'fingerprint_schema':2,'condition':a.condition,'physical_mouse_to_screen_measured':False,'built_code':actual_code}
    manifest.update(time_step_candidate=a.candidate_hz is not None,candidate_hz=a.candidate_hz,default_model_changed=False)
    manifest_path=OUT/(tag+'_receipt.json');manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    startup=None
    if os.name=='nt':
        startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
    started=time.perf_counter()
    try:
        candidate_args=['--profile-physics-hz',str(a.candidate_hz)] if a.candidate_hz else []
        process=subprocess.run([str(exe),'--patient-profile',str(OUT),'--profile-seconds',str(a.seconds),'--profile-warmup',str(a.warmup),
            '--profile-tag',tag,'--patient-model',name,'--profile-input-sha',signature,'-screen-width','1280','-screen-height','720',
            '-screen-fullscreen','0','-logFile',str(OUT/(tag+'_player.log')),*candidate_args],timeout=a.seconds+180,startupinfo=startup)
        result=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {}
        elapsed=time.perf_counter()-started
        manifest.update(state='complete',process_returncode=process.returncode,elapsed_process_wall_seconds=elapsed,
            passed=process.returncode==0 and result.get('passed') is True and result.get('profile_input_sha256')==signature
                and result.get('duration_wall_seconds',0)>=a.seconds and elapsed>=a.seconds)
    except Exception as exc:
        manifest.update(state='failed',passed=False,error=str(exc));raise
    finally:manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest),flush=True)
    if not manifest['passed']:raise RuntimeError('Runtime profile failed; evidence retained')


if __name__=='__main__':main()
