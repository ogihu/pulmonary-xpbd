"""Export a patient-pipeline ROM candidate to the Unity candidate folder (never to the deployed models).

The gate requires the pipeline's spatial, time and candidate records to be complete and passed under the
current pipeline digest, and the level/model/time files to match the signatures those records hold.
The binary layout is the existing export_p2_runtime.export, unchanged.

  python -m src.p2_pipeline_export --tag patient9                       # gated export to P2Candidate
  python -m src.p2_pipeline_export --self-test                          # stored patient 52 -> byte comparison
"""
import argparse,json
from pathlib import Path
from .p2_patient_pipeline import PIPELINE,NEW,RECORDS,pipeline_digest,read,write,strict
from .file_hash import sha256_file as sha
from .project import TARGET

CANDIDATE=TARGET/'P2Candidate'


def gate(tag,folder=None):
    """Problems that forbid export; empty when every record and file matches its signature."""
    folder=folder or PIPELINE/tag;digest=pipeline_digest();problems=[]
    if not strict(tag):problems.append('smoke/check runs are never exported')
    records={stage:read(folder/RECORDS[stage]) for stage in ('spatial','time','candidate')}
    for stage,record in records.items():
        if record.get('state')!='complete' or record.get('passed') is not True:
            problems.append(f"{stage}: state {record.get('state')}, passed {record.get('passed')}")
        if record.get('implementation_sha256')!=digest:problems.append(f'{stage}: implementation digest differs from the current pipeline')
    spatial,temporal,candidate=records['spatial'],records['time'],records['candidate']
    level=folder/f"P2_level{candidate.get('spatial_reference_level')}.npz";model=folder/'P2_reduced_candidate.npz'
    if not level.is_file() or not model.is_file():problems.append('level or model file missing');return problems,level,model
    level_sha=sha(level)
    if not (level_sha==candidate.get('source_reference_sha256')==temporal.get('source_reference_sha256')==spatial.get('artifact_sha256',{}).get(level.name)):
        problems.append('spatial level differs between the spatial, time and candidate records')
    if sha(model)!=candidate.get('model_sha256'):problems.append('reduced model changed after validation')
    if candidate.get('time_convergence_signature')!=temporal.get('signature'):problems.append('candidate used another time-convergence record')
    return problems,level,model


def patient_number(tag):
    return int(tag[len('patient'):])


def run(tag,output=CANDIDATE,folder=None):
    from .export_p2_runtime import export
    folder=folder or PIPELINE/tag;problems,level,model=gate(tag,folder)
    if problems:
        result={'tag':tag,'passed':False,'exported':False,'problems':problems};write(folder/'P2_runtime_export.json',result);return result
    candidate=read(folder/RECORDS['candidate'])
    report=export(patient_number(tag),output,candidate,model,level)
    report.update(passed=True,exported=True,tag=tag,destination=str(output),deployed_models_modified=False,
        pipeline_digest=pipeline_digest(),level_file=str(level),model_file=str(model),
        quadrature_health_exported=False,note='candidate folder only; deployment replacement is a separate, later step')
    write(folder/'P2_runtime_export.json',report);return report


def self_test(scratch):
    """Stored, deployed-candidate patient 52 inputs must reproduce the existing candidate binaries byte for byte."""
    from .export_p2_runtime import export
    record=json.loads((NEW/'patient52_P2_candidate_validation.json').read_text(encoding='utf-8'))
    level=NEW/f"patient52_P2_level{record['spatial_reference_level']}.npz";model=NEW/'patient52_P2_reduced_candidate.npz'
    report=export(52,scratch,record,model,level);rows={}
    for suffix,key in (('.bytes','binary_sha256'),('.health.bytes','health_binary_sha256'),('.parity.bytes','parity_binary_sha256')):
        existing=CANDIDATE/f'PatientP2_52{suffix}'
        rows[suffix]={'new':report[key],'existing':sha(existing) if existing.is_file() else None}
        rows[suffix]['identical']=rows[suffix]['new']==rows[suffix]['existing']
    gates={tag:gate(tag)[0] for tag in ('check_patient52','smoke_tube')}
    result={'byte_comparison_with_existing_candidate':rows,'all_identical':all(r['identical'] for r in rows.values()),
        'gate_rejections':gates,'gate_rejects_check_and_smoke_runs':all(gates.values()),'scratch_folder':str(scratch),
        'scratch_files_are_not_for_use':True}
    write(PIPELINE/'p2_pipeline_export_self_test.json',result);return result


def pipeline_layout_test(scratch):
    """Stored patient 52 files rearranged in the pipeline layout with current-digest records: the gated path must
    reproduce the existing candidate binaries, and each broken link must be rejected. The records are a fixture, not results."""
    import shutil
    folder=scratch/'pipeline_layout';out=scratch/'pipeline_layout_export';folder.mkdir(parents=True,exist_ok=True)
    stored=json.loads((NEW/'patient52_P2_candidate_validation.json').read_text(encoding='utf-8'));digest=pipeline_digest()
    level=folder/f"P2_level{stored['spatial_reference_level']}.npz";model=folder/'P2_reduced_candidate.npz'
    for source,target in ((NEW/f"patient52_P2_level{stored['spatial_reference_level']}.npz",level),(NEW/'patient52_P2_reduced_candidate.npz',model)):
        if not target.exists() or sha(target)!=sha(source):shutil.copyfile(source,target)
    level_sha=sha(level);fixture={'fixture_not_a_result':True,'implementation_sha256':digest,'state':'complete','passed':True}
    records={'spatial':{**fixture,'artifact_sha256':{level.name:level_sha}},
        'time':{**fixture,'signature':'fixture_time_signature','source_reference_sha256':level_sha},
        'candidate':{**stored,**fixture,'time_convergence_signature':'fixture_time_signature'}}
    def save(changes=None):
        for stage,record in records.items():write(folder/RECORDS[stage],{**record,**((changes or {}).get(stage,{}))})
    save();report=run('patient52',out,folder);rows={}
    for suffix,key in (('.bytes','binary_sha256'),('.health.bytes','health_binary_sha256'),('.parity.bytes','parity_binary_sha256')):
        rows[suffix]=report.get(key)==sha(CANDIDATE/f'PatientP2_52{suffix}')
    broken={'time_state_partial':{'time':{'state':'partial'}},'candidate_other_time_record':{'candidate':{'time_convergence_signature':'other'}},
        'spatial_other_level':{'spatial':{'artifact_sha256':{level.name:'0'*64}}},'model_changed':{'candidate':{'model_sha256':'0'*64}},
        'old_digest':{'spatial':{'implementation_sha256':'0'*64}}}
    rejected={}
    for name,changes in broken.items():save(changes);rejected[name]=gate('patient52',folder)[0]
    save();check_tag=gate('check_patient52',folder)[0]
    result={'fixture_not_a_result':True,'gated_export_passed':report.get('passed') is True,'identical_to_existing_candidate':rows,
        'all_identical':report.get('passed') is True and all(rows.values()),'broken_links_rejected':{k:bool(v) for k,v in rejected.items()},
        'rejection_messages':rejected,'check_tag_rejected':bool(check_tag),'export_report_has_model_sha256':report.get('model_sha256')==stored['model_sha256'],
        'scratch_folder':str(scratch)}
    result['passed']=result['all_identical'] and all(result['broken_links_rejected'].values()) and result['check_tag_rejected'] and result['export_report_has_model_sha256']
    write(PIPELINE/'p2_pipeline_export_layout_test.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag');p.add_argument('--self-test',action='store_true')
    p.add_argument('--layout-test',action='store_true')
    a=p.parse_args()
    if a.layout_test:result=pipeline_layout_test(PIPELINE/'export_self_test_scratch')
    elif a.self_test:result=self_test(PIPELINE/'export_self_test_scratch')
    elif a.tag:result=run(a.tag)
    else:p.error('--tag or --self-test')
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,dict) or k in ('byte_comparison_with_existing_candidate','gate_rejections')},indent=1))
    return 0 if result.get('passed',result.get('all_identical')) else 1


if __name__=='__main__':raise SystemExit(main())
