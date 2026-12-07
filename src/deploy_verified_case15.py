"""Deploy the completed patient15 test before the remaining offline studies finish."""
import json,subprocess,sys
from .project import CODE,OUT,compile_unity,unity_inputs
from .extended_reference_run import EXT
from .finalize_extended import publish15
from .runtime_deployment import quarantine15


def main():
    path=EXT/'patient15_deployment.json';result={'state':'running','passed':False,'clinical_validation':False}
    path.write_text(json.dumps(result),encoding='utf-8')
    try:
        if not publish15():raise RuntimeError('Patient15 five-cycle/model publication gates did not pass')
        subprocess.run([sys.executable,'-m','src.run_verified_upgrade'],cwd=CODE,check=True);compile_unity()
        subprocess.run([sys.executable,'-m','src.patient_runtime_profile','--patient','15','--seconds','120','--warmup','15',
            '--tag','patient15_120s_extended_early','--condition','no_concurrent_project_FEM','--build'],cwd=CODE,check=True)
        subprocess.run([sys.executable,'-m','src.patient_runtime_profile','--patient','42','--seconds','30','--warmup','5',
            '--tag','patient42_early_release_check','--condition','no_concurrent_project_FEM','--build'],cwd=CODE,check=True)
        active=json.loads((OUT/'patient42_early_release_check.json').read_text(encoding='utf-8'));active['input_sha256']=unity_inputs()
        (OUT/'patient_reduced_render.json').write_text(json.dumps(active,indent=2),encoding='utf-8')
        result.update(state='complete',passed=True,patient15_available_in_Unity=True,input_sha256=unity_inputs())
    except Exception as exc:
        result.update(state='failed',error=str(exc),patient15_available_in_Unity=False,quarantine=str(quarantine15()))
        compile_unity()
        raise
    finally:path.write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
