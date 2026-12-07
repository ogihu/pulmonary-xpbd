"""Profile the P2 candidate in a copy of the deployed player; the deployed build is not modified."""
import argparse,hashlib,json,shutil,subprocess,time
from pathlib import Path
from .project import OUT as RECEIPTS,TARGET

CANDIDATE=TARGET/'P2Candidate'


from .file_hash import sha256_file as sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=300);p.add_argument('--warmup',type=float,default=30)
    a=p.parse_args();build=TARGET/'Build';copy=CANDIDATE/'PlayerCopy';out=CANDIDATE/'profiles';out.mkdir(parents=True,exist_ok=True)
    receipt=json.loads((RECEIPTS/'player_code_receipt.json').read_text(encoding='utf-8'))
    current={'source_sha256':{str(x.relative_to(TARGET)):sha(x) for x in sorted((TARGET/'Assets'/'Scripts').glob('*.cs'))},
        'assembly_sha256':sha(build/'PulmonaryResearch_Data'/'Managed'/'Assembly-CSharp.dll'),'exe_sha256':sha(build/'PulmonaryResearch.exe')}
    if current!=receipt:raise SystemExit('Deployed player is not the receipted build of the current scripts')
    if not copy.exists():shutil.copytree(build,copy)
    models=copy/'PulmonaryResearch_Data'/'StreamingAssets'/'Models'
    for name in ('PatientP2_52.bytes','PatientP2_52.health.bytes'):shutil.copy2(CANDIDATE/name,models/name)
    results={}
    for tag,model in (('p2_52','PatientP2_52.bytes'),('p1_52_baseline','PatientNonlinear_52.bytes')):
        startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
        report=out/(tag+'.json');report.unlink(missing_ok=True);started=time.perf_counter()
        process=subprocess.run([str(copy/'PulmonaryResearch.exe'),'--patient-profile',str(out),'--profile-seconds',str(a.seconds),
            '--profile-warmup',str(a.warmup),'--profile-tag',tag,'--patient-model',model,'-screen-width','1280','-screen-height','720',
            '-screen-fullscreen','0','-logFile',str(out/(tag+'_player.log'))],timeout=a.seconds+300,startupinfo=startup)
        result=json.loads(report.read_text(encoding='utf-8')) if report.exists() else {}
        results[tag]={'returncode':process.returncode,'elapsed_s':time.perf_counter()-started,'model_sha256':sha(models/model),**result}
        print(json.dumps({tag:results[tag]},indent=1),flush=True)
    (out/'summary.json').write_text(json.dumps({'player_receipt_matches_scripts':True,'deployed_build_modified':False,
        'seconds':a.seconds,'warmup':a.warmup,'results':results},indent=2),encoding='utf-8')


if __name__=='__main__':main()
