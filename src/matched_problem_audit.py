"""Fail closed when static/dynamic patient checks use different problems."""
import json
from pathlib import Path


def main():
    out=Path(__file__).resolve().parents[2]/'03_분석결과'/'09_verified_upgrade'
    benchmark=json.loads((out/'patient_projector_benchmark.json').read_text(encoding='utf-8'))
    cases=[]
    for case in benchmark['cases']:
        patient=case['patient_id']
        static=json.loads((out/f'patient_{patient:02d}_coupled_static_verification.json').read_text(encoding='utf-8'))
        dynamic_signature=case.get('problem_contract',{}).get('problem_sha256')
        static_signature=static.get('problem_contract',{}).get('problem_sha256')
        cases.append({'patient_id':patient,'matched':bool(dynamic_signature and dynamic_signature==static_signature),
                      'problem_sha256':dynamic_signature,'static_passed':static['passed']})
    report={'objective':'FEM-level accuracy versus real-time pulmonary artery interaction',
            'passed':bool(cases) and all(c['matched'] and c['static_passed'] for c in cases),
            'cases':cases,'current_scope':'matched linear baseline; dynamic and static metrics remain separate',
            'PULSE_is_non_equivalent_external_comparison':True,
            'patient_realtime_interaction_verified':False}
    (out/'matched_problem_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
