"""Re-measure ALL historical patient fields; do not select by solver success.

Coordinates only. Old simulations are not rerun and no force-equilibrium or
clinical accuracy claim is attached to this population summary.
"""
from pathlib import Path
import json
import numpy as np
import yaml
from .project_paths import dataset_root,REFERENCE_COORDINATE_FILE
from .build_manifest import _load_all_reference_points
from .vtk_loader import result_path,read_unstructured_grid,grid_points_m,topology_signature


def describe(values,seed=20261026):
    values=np.asarray(values,dtype=float)
    if values.size==0:return None
    rng=np.random.default_rng(seed)
    boot=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
    return {'n':len(values),'mean_relative_rmse':float(values.mean()),'median_relative_rmse':float(np.median(values)),
        'q25':float(np.percentile(values,25)),'q75':float(np.percentile(values,75)),
        'p95':float(np.percentile(values,95)),'maximum':float(values.max()),
        'mean_bootstrap_95CI':np.percentile(boot,[2.5,97.5]).tolist(),
        'bootstrap_unit':'patient','bootstrap_replicates':10000,'seed':seed}


def main():
    root=Path(__file__).resolve().parents[2];cfg_path=root/'02_분석코드'/'config.yaml'
    data=dataset_root(cfg_path,yaml.safe_load(cfg_path.read_text(encoding='utf-8')))
    references=_load_all_reference_points(data/REFERENCE_COORDINATE_FILE)
    out=root/'03_분석결과'/'09_verified_upgrade';profile=json.loads((out/'population_profile.json').read_text(encoding='utf-8'))
    groups={r['patient_id']:r['group'] for r in profile['cases']};records=[]
    for patient in range(1,61):
        record={'patient_id':patient,'group':groups[patient]}
        try:
            target=read_unstructured_grid(result_path(data,patient,206,20))
            old_path=root/'03_분석결과'/'02_4.1-4.3_단일예제'/f'patient_{patient:02d}'/f'XPBD_PATIENT_{patient:02d}_MODULUS_206_PRESSURE_20.vtk'
            if not old_path.exists():raise FileNotFoundError('No saved XPBD field')
            old=read_unstructured_grid(old_path)
            if topology_signature(target)!=topology_signature(old):raise ValueError('Topology mismatch')
            fem=grid_points_m(target)-references[patient];pred=grid_points_m(old)-references[patient]
            denominator=np.linalg.norm(fem)
            if denominator<=0 or not np.isfinite(pred).all():raise ValueError('Invalid displacement')
            record.update(status='available',relative_displacement_rmse=float(np.linalg.norm(pred-fem)/denominator))
        except Exception as error:record.update(status='unavailable',reason=str(error))
        records.append(record)
    valid=[r for r in records if r['status']=='available']
    result={'condition':{'modulus_kpa':206,'pressure_mmhg':20},'cohort_n':60,
        'available_n':len(valid),'unavailable_n':60-len(valid),'patients_excluded_by_error':[],
        'solver_rerun':False,'coordinates_remeasured':True,'force_equilibrium_verified':False,
        'clinical_validation':False,'scope':'historical_saved_field_coordinate_comparison_only',
        'all_patients':describe([r['relative_displacement_rmse'] for r in valid]),
        'strata':{g:describe([r['relative_displacement_rmse'] for r in valid if r['group']==g]) for g in sorted(set(groups.values()))},
        'cases':records}
    (out/'population_error_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
