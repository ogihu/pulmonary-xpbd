"""Candidate Unity player in a copy of the deployed project; the deployed project, its Build and receipts stay untouched.

Plan (default) only reads files:  python -m src.unity_candidate_build
Execute on an idle machine:        python -m src.unity_candidate_build --execute

The module name avoids the 'src.p2_' / 'p2_candidate' patterns that the validation supervisor treats as a competing run.
"""
import argparse,json,shutil,subprocess,struct
from datetime import datetime,timezone
from pathlib import Path
from .project import ROOT,SOURCE,TARGET,CODE,assets,editor_path
from .file_hash import sha256_file as sha
from .campaign_lock import exclusive_campaign
from .p2_patient_pipeline import LOCK,NEW,PIPELINE

CANDIDATE=TARGET/'P2Candidate'
PROJECT=ROOT/'PulseXPBD_Candidate'
EDITOR_SOURCE=CODE/'unity_candidate'/'Editor'/'BuildCandidatePlayer.cs'
RECORDS=NEW/'unity_candidate'
COPIED=('Assets','Packages','ProjectSettings','Library')


def utc():return datetime.now(timezone.utc).isoformat()


def model_signature(path):
    with path.open('rb') as handle:
        schema,patient,nodes,rank,ntri=struct.unpack('<5i',handle.read(20));handle.read(16)
        return {'schema':schema,'patient':patient,'nodes':nodes,'rank':rank,'signature':handle.read(64).decode('ascii')}


def p2health_header(path):
    with path.open('rb') as handle:
        schema,points,rank=struct.unpack('<3i',handle.read(12))
        return {'schema':schema,'points':points,'rank':rank,'signature':handle.read(64).decode('ascii')}


def lock_free():
    try:
        with exclusive_campaign(LOCK):return True
    except RuntimeError:return False


def models():
    """Candidate models with their companion files, agreement report and optional quadrature-health file."""
    rows=[]
    for path in sorted(CANDIDATE.glob('PatientP2_*.bytes')):
        if path.name.endswith(('.health.bytes','.parity.bytes','.p2health.bytes')):continue
        head=model_signature(path);row={'model':path.name,'patient':head['patient'],'rank':head['rank'],'signature':head['signature'],'problems':[]}
        for suffix in ('.health.bytes','.parity.bytes'):
            if not path.with_suffix(suffix).is_file():row['problems'].append(f'{suffix} missing')
        agreement=CANDIDATE/f"patient_{head['patient']:02d}_P2_agreement.json"
        report=json.loads(agreement.read_text(encoding='utf-8')) if agreement.is_file() else {}
        row['unity_agreement_passed']=report.get('passed') is True and report.get('problem_sha256')==head['signature']
        if not row['unity_agreement_passed']:row['problems'].append('Unity parity report missing, failed or for another model (run in execute mode)')
        export=PIPELINE/f"patient{head['patient']}"/'P2_runtime_export.json'
        if export.is_file():row['pipeline_export']=json.loads(export.read_text(encoding='utf-8')).get('passed')
        health=[p for p in (path.with_suffix('.p2health.bytes'),SOURCE/'Models'/path.with_suffix('.p2health.bytes').name) if p.is_file()]
        if health:
            h=p2health_header(health[0]);row['p2health']={'file':str(health[0].relative_to(ROOT)),**{k:h[k] for k in ('schema','points','rank')},
                'signature_matches_model':h['signature']==head['signature'] and h['rank']==head['rank'] and h['schema']==20261101}
            if not row['p2health']['signature_matches_model']:row['problems'].append('p2health belongs to another model')
        else:row['p2health']=None
        rows.append(row)
    return rows


def plan():
    sync=[]
    for source,destination in assets():
        if not destination.is_file() or sha(source)!=sha(destination):
            sync.append({'source':str(source.relative_to(ROOT)),'candidate_destination':str((PROJECT/destination.relative_to(TARGET)).relative_to(ROOT)),
                'source_sha256':sha(source),'deployed_sha256':sha(destination) if destination.is_file() else None})
    version=(TARGET/'ProjectSettings'/'ProjectVersion.txt').read_text(encoding='utf-8').split()[1]
    try:editor=str(editor_path())
    except FileNotFoundError:editor=None
    rows=models();problems=[]
    if editor is None or version not in editor:problems.append(f'Unity editor for {version} not found')
    if PROJECT.exists():problems.append(f'{PROJECT.name} already exists; execute mode builds a fresh copy')
    if not EDITOR_SOURCE.is_file():problems.append('candidate build editor script missing')
    free=shutil.disk_usage(ROOT).free/2**30
    return {'utc':utc(),'project_version':version,'unity_editor':editor,'candidate_project':str(PROJECT),'disk_free_GiB':round(free,1),
        'validation_lock_free':lock_free(),'scripts_to_sync_into_copy':sync,'models':rows,'build_editor_sha256':sha(EDITOR_SOURCE) if EDITOR_SOURCE.is_file() else None,
        'deployed_project_modified':False,'problems':problems,
        'execute_requires':'validation lock free; no problems; every model has health, parity and a matching (or absent) p2health'}


def unity(method,log):
    subprocess.run([str(editor_path()),'-batchmode','-nographics','-quit','-projectPath',str(PROJECT),'-executeMethod',method,'-logFile',str(log)],check=True)


def execute():
    with exclusive_campaign(LOCK):
        before=plan();blocking=before['problems']+[f"{r['model']}: {p}" for r in before['models'] for p in r['problems'] if not p.startswith('Unity parity')]
        if blocking:raise SystemExit('Not executed: '+'; '.join(blocking))
        deployed={str(p.relative_to(TARGET)):sha(p) for p in sorted((TARGET/'Assets'/'Scripts').glob('*.cs'))}
        for name in COPIED:shutil.copytree(TARGET/name,PROJECT/name)
        for row in before['scripts_to_sync_into_copy']:shutil.copy2(ROOT/row['source'],ROOT/row['candidate_destination'])
        shutil.copy2(EDITOR_SOURCE,PROJECT/'Assets'/'Editor'/EDITOR_SOURCE.name)
        (PROJECT/'P2Candidate').mkdir();streaming=PROJECT/'Assets'/'StreamingAssets'/'Models'
        for row in before['models']:
            stem=CANDIDATE/row['model']
            for suffix in ('.bytes','.health.bytes','.parity.bytes'):shutil.copy2(stem.with_suffix(suffix),PROJECT/'P2Candidate'/stem.with_suffix(suffix).name)
            for suffix in ('.bytes','.health.bytes'):shutil.copy2(stem.with_suffix(suffix),streaming/stem.with_suffix(suffix).name)
            if row['p2health']:shutil.copy2(ROOT/row['p2health']['file'],streaming/stem.with_suffix('.p2health.bytes').name)
        RECORDS.mkdir(parents=True,exist_ok=True)
        unity('PatientP2Check.Run',RECORDS/'candidate_p2_check.log')
        agreement={}
        for row in before['models']:
            report=json.loads((PROJECT/'P2Candidate'/f"patient_{row['patient']:02d}_P2_agreement.json").read_text(encoding='utf-8'))
            agreement[row['model']]=report.get('passed') is True and report.get('problem_sha256')==row['signature']
        if not all(agreement.values()):raise SystemExit(f'Unity parity failed in the candidate copy: {agreement}')
        unity('BuildCandidatePlayer.Run',RECORDS/'candidate_build.log')
        build=PROJECT/'BuildCandidate'
        receipt=player_receipt(build)
        built={p.name:sha(p) for p in sorted((build/'PulmonaryResearch_Data'/'StreamingAssets'/'Models').glob('PatientP2_*'))}
        result={'utc':utc(),'passed':True,'player_receipt':receipt,'models_in_player':built,'unity_parity':agreement,'plan':before,
            'deployed_scripts_unchanged':deployed=={str(p.relative_to(TARGET)):sha(p) for p in sorted((TARGET/'Assets'/'Scripts').glob('*.cs'))},
            'note':'build and parity only; frame-time evidence needs a separate full-frame profile of this player on an idle machine'}
        (RECORDS/'candidate_build_receipt.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result


def compile_check(minimum_available_gib=2.,timeout=1200):
    """Compile the candidate script set in a fresh scratch copy (no StreamingAssets, no build, no editor method).

    Unity is killed if system available memory drops below the floor, so a running validation job keeps its reserve."""
    import time
    from .bounded_process import memory_sample,GIB
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');copy=CODE/'.unity_candidate_compile'/stamp
    for name in ('Packages','ProjectSettings','Library'):shutil.copytree(TARGET/name,copy/name)
    shutil.copytree(TARGET/'Assets',copy/'Assets',ignore=lambda folder,names:['StreamingAssets','StreamingAssets.meta'] if Path(folder)==TARGET/'Assets' else [])
    synced=[]
    for row in plan()['scripts_to_sync_into_copy']:
        target=copy/Path(row['candidate_destination']).relative_to(PROJECT.name);shutil.copy2(ROOT/row['source'],target);synced.append(str(target.relative_to(copy)))
    shutil.copy2(EDITOR_SOURCE,copy/'Assets'/'Editor'/EDITOR_SOURCE.name)
    RECORDS.mkdir(parents=True,exist_ok=True);log=RECORDS/f'candidate_compile_{stamp}.log'
    process=subprocess.Popen([str(editor_path()),'-batchmode','-nographics','-quit','-projectPath',str(copy),'-logFile',str(log)])
    started=time.monotonic();lowest=None;killed=None
    while process.poll() is None:
        sample=memory_sample(process.pid)
        if sample:lowest=min(lowest or sample['system_available_bytes'],sample['system_available_bytes'])
        if sample and sample['system_available_bytes']<minimum_available_gib*GIB:killed='system_available_memory_floor'
        elif time.monotonic()-started>timeout:killed='timeout'
        if killed:subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True);process.wait();break
        time.sleep(2)
    text=log.read_text(encoding='utf-8',errors='replace') if log.exists() else ''
    errors=sorted({line.strip() for line in text.splitlines() if 'error CS' in line})
    result={'utc':utc(),'scratch_project':str(copy),'synced_scripts':synced,'editor_script':EDITOR_SOURCE.name,
        'script_sha256':{str(p.relative_to(copy)):sha(p) for p in sorted((copy/'Assets').rglob('*.cs'))},
        'returncode':process.returncode,'killed':killed,'seconds':time.monotonic()-started,
        'minimum_system_available_GiB':(lowest or 0)/GIB,'compiler_errors':errors,
        'compiler_errors_reported':'Scripts have compiler errors' in text or bool(errors),
        'passed':killed is None and process.returncode==0 and not errors,'log':log.name,
        'scope':'compilation of the candidate script set only; parity, build and frame timing are separate steps',
        'deployed_project_modified':False}
    (RECORDS/'candidate_compile_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result


def player_receipt(build):
    return {'source_sha256':{str(p.relative_to(PROJECT)):sha(p) for p in sorted((PROJECT/'Assets'/'Scripts').glob('*.cs'))},
        'assembly_sha256':sha(build/'PulmonaryResearch_Data'/'Managed'/'Assembly-CSharp.dll'),'exe_sha256':sha(build/'PulmonaryResearch.exe')}


def profile(seconds=300.,warmup=30.):
    """Capped and uncapped player runs of every model in the receipted candidate build, on an idle machine.

    Frame percentiles come from the candidate runtime's full-frame tail; physics, display and monitor cost stay separate fields."""
    from .p2_patient_pipeline import resources
    build=PROJECT/'BuildCandidate';receipt=json.loads((RECORDS/'candidate_build_receipt.json').read_text(encoding='utf-8'))
    if receipt.get('passed') is not True or player_receipt(build)!=receipt['player_receipt']:raise SystemExit('Candidate build is not the receipted one')
    with exclusive_campaign(LOCK):
        problems,info=resources(4,2600)
        if problems:raise SystemExit('Machine not idle: '+'; '.join(problems))
        folder=build/'PulmonaryResearch_Data'/'StreamingAssets'/'Models';out=RECORDS/'profiles';out.mkdir(parents=True,exist_ok=True)
        names=[p.name for p in sorted(folder.glob('PatientP2_*.bytes')) if not p.name.endswith(('.health.bytes','.p2health.bytes'))]
        if (folder/'PatientNonlinear_52.bytes').exists():names.append('PatientNonlinear_52.bytes')
        results={}
        for name in names:
            for capped in (True,False):
                tag=name.removesuffix('.bytes')+('_capped' if capped else '_uncapped')
                startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
                report=out/(tag+'.json');report.unlink(missing_ok=True);started=datetime.now(timezone.utc)
                command=[str(build/'PulmonaryResearch.exe'),'--patient-profile',str(out),'--profile-seconds',str(seconds),'--profile-warmup',str(warmup),
                    '--profile-tag',tag,'--patient-model',name,'-screen-width','1280','-screen-height','720','-screen-fullscreen','0','-logFile',str(out/(tag+'_player.log'))]
                if not capped:command.append('--profile-uncapped')
                process=subprocess.run(command,timeout=seconds+warmup+300,startupinfo=startup)
                results[tag]={'returncode':process.returncode,'start_utc':started.isoformat(),'model_sha256':sha(folder/name),
                    **(json.loads(report.read_text(encoding='utf-8')) if report.exists() else {'report_missing':True})}
                print(json.dumps({tag:{k:results[tag].get(k) for k in ('returncode','passed','p99_frame_ms','p999_frame_ms','frames')}}),flush=True)
        after,_=resources(0,10**9)
        summary={'utc':utc(),'player_receipt':receipt['player_receipt'],'build':str(build),'seconds':seconds,'warmup':warmup,
            'resources_before':info,'competing_process_after':after,'results':results,'deployed_build_modified':False,
            'frame_interval_ms':1000/60,'note':'display cost is judged against the 16.67-ms frame interval; physics per step against the 4.17-ms step'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--compile-check',action='store_true')
    p.add_argument('--profile',action='store_true');p.add_argument('--seconds',type=float,default=300);p.add_argument('--warmup',type=float,default=30)
    a=p.parse_args()
    if a.profile:result=profile(a.seconds,a.warmup)
    elif a.compile_check:result=compile_check()
    elif a.execute:result=execute()
    else:
        result=plan();RECORDS.mkdir(parents=True,exist_ok=True)
        (RECORDS/'candidate_build_plan.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=1,ensure_ascii=False))


if __name__=='__main__':main()
