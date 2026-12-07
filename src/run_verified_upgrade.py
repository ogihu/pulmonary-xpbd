"""Repeatable local checks and asset sync. No network and no legacy-result overwrite."""
from pathlib import Path
import subprocess
import sys
import shutil
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import hashlib


def main():
    code=Path(__file__).resolve().parents[1];root=code.parent
    output=root/'03_분석결과'/'09_verified_upgrade'
    output.mkdir(parents=True,exist_ok=True)
    status_path=output/'pipeline_status.json'
    status_path.write_text(json.dumps({'state':'running','started_utc':datetime.now(timezone.utc).isoformat()}),encoding='utf-8')
    from .patient_reduced import recipe_digest
    reduced_path=output/'patient_09_3d_reduced.json'
    reduced=json.loads(reduced_path.read_text(encoding='utf-8')) if reduced_path.exists() else {}
    if not reduced.get('passed') or reduced.get('model_recipe_sha256')!=recipe_digest() or not (root/'PulseOrganSim'/'Assets'/'Models'/'PatientReduced.bytes').exists():
        subprocess.run([sys.executable,'-m','src.upgrade_patient_3d','--patient','9','--rank','8','--export'],cwd=code,check=True)
    commands=[['-m','pytest','tests','-q',f'--junitxml={output / "python_tests.xml"}'],['-m','src.tube_benchmark'],
        ['-m','src.validate_tissue'],['-m','src.tissue_xpbd'],['-m','src.paired_inflation'],['-m','src.population_profile'],['-m','src.audit_open_sources'],['-m','src.export_patient_runtime']]
    for command in commands:
        result=subprocess.run([sys.executable,*command],cwd=code)
        if result.returncode:
            status_path.write_text(json.dumps({'state':'failed','command':command,'returncode':result.returncode}),encoding='utf-8')
            raise SystemExit(result.returncode)
    for name in ('tube_same_mesh_verification.json','tissue_xpbd_material_verification.json'):
        if json.loads((output/name).read_text())['passed'] is not True:
            status_path.write_text(json.dumps({'state':'failed','failed_report':name}),encoding='utf-8')
            raise SystemExit(f'Numerical verification failed: {name}')
    source=root/'PulseOrganSim'/'Assets';destination=root/'PulseXPBD_Standalone'/'Assets'
    for name in ('VerifiedTubeModel.json','VerifiedTubeFixture.json','MeasuredPAP.json','PairedInflation.json','PopulationProfile.json'):
        shutil.copy2(source/'Models'/name,destination/'Models'/name)
    for name in ('VerifiedTetStepper.cs','VerifiedTubeRuntime.cs','PairedInflationPanel.cs','RuntimePerformanceCheck.cs'):
        shutil.copy2(source/'Scripts'/name,destination/'Scripts'/name)
    shutil.copy2(source/'Editor'/'VerifiedUpgradeCheck.cs',destination/'Editor'/'VerifiedUpgradeCheck.cs')
    streaming=destination/'StreamingAssets'/'Models';streaming.mkdir(parents=True,exist_ok=True)
    for name in ('VerifiedTubeModel.json','MeasuredPAP.json','PairedInflation.json','PopulationProfile.json'):
        shutil.copy2(source/'Models'/name,streaming/name)
    from .project import assets,unity_inputs
    for original,target in assets():
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(original,target)
    suites=ET.parse(output/'python_tests.xml').getroot().iter('testsuite')
    test_count=sum(int(s.get('tests','0'))-int(s.get('skipped','0')) for s in suites)
    files=[*sorted((code/'src').glob('*.py')),*sorted((code/'tests').glob('*.py')),code/'config.yaml',code/'config_verified.yaml',*sorted((source/'Scripts').glob('*.cs')),
        source/'Editor'/'VerifiedUpgradeCheck.cs',*sorted((source/'Models').glob('*.json'))]
    try:
        unity_receipt=json.loads((output/'unity_build_receipt.json').read_text(encoding='utf-8'))
        unity_current=unity_receipt.get('passed') is True and unity_receipt.get('input_sha256')==unity_inputs()
    except (OSError,ValueError):unity_current=False
    status={'state':'passed_supported_verification_scope' if unity_current else 'passed_python_unity_pending',
        'completed_utc':datetime.now(timezone.utc).isoformat(),
        'input_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'python_tests':'passed','tests_passed':test_count,'linear_tube':json.loads((output/'tube_same_mesh_verification.json').read_text())['passed'],
        'tissue_2d_XPBD':json.loads((output/'tissue_xpbd_material_verification.json').read_text())['passed'],
        'assets_synchronized':True,'unity_compilation_required_after_script_changes':not unity_current,
        'unity_build_receipt_current':unity_current,
        'three_dimensional_patient_HGO_validation':False,'patient_specific_motion_validation':False,
        'historical_cohort_revalidated':False}
    (output/'pipeline_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in status.items() if k!='input_sha256'},indent=2))


if __name__=='__main__':main()
