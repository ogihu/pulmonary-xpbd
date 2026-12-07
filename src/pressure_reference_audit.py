"""Pressure response audit from original PULSE fields, without tuning a solver."""
from pathlib import Path
import json
import numpy as np
import yaml
import argparse
from .build_manifest import _load_all_reference_points
from .project_paths import REFERENCE_COORDINATE_FILE
from .vtk_loader import topology_signature
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,result_path,read_unstructured_grid,grid_points_m


def pressure_diagnostics(fields):
    u20,u30,u35=[np.asarray(x,dtype=float).ravel() for x in fields]
    slope=(u30-u20)/10
    intercept=u20-20*slope
    denominator=float(slope@slope)
    if denominator<=0:raise ValueError('No pressure response')
    return {'fit_pressures_mmhg':[20,30],'held_out_pressure_mmhg':35,
        'held_out_linear_prediction_relative_error':float(np.linalg.norm(35*slope+intercept-u35)/np.linalg.norm(u35)),
        'effective_zero_pressure_intercept_mmhg':float(-(slope@intercept)/denominator),
        'zero_intercept_orthogonal_component_relative':float(np.linalg.norm(intercept-slope*(slope@intercept)/denominator)/np.linalg.norm(u20)),
        'interpretation':'diagnostic_only_not_a_measured_reference_pressure_or_prestress_reconstruction',
        'solver_parameters_changed':False}


def main():
    root=Path(__file__).resolve().parents[2];cfg_path=root/'02_분석코드'/'config.yaml'
    cfg=yaml.safe_load(cfg_path.read_text(encoding='utf-8'));data=dataset_root(cfg_path,cfg)
    parser=argparse.ArgumentParser();parser.add_argument('--patients',type=int,nargs='+',default=list(range(1,61)))
    parser.add_argument('--moduli',type=int,nargs='+',default=[268]);args=parser.parse_args()
    references=_load_all_reference_points(data/REFERENCE_COORDINATE_FILE)
    records=[]
    for patient in args.patients:
        for modulus in args.moduli:
            try:
                fields=[];signature=None
                for pressure in (20,30,35):
                    grid=read_unstructured_grid(result_path(data,patient,modulus,pressure))
                    current=topology_signature(grid)
                    if signature is not None and signature!=current:raise ValueError('Topology differs across pressures')
                    signature=current
                    fields.append(grid_points_m(grid)-references[patient])
                record={'patient_id':patient,'modulus_kpa':modulus,'status':'available',**pressure_diagnostics(fields)}
            except Exception as error:record={'patient_id':patient,'modulus_kpa':modulus,'status':'unavailable','reason':str(error)}
            records.append(record)
        print(f'Pressure reference audit {patient:02d} complete',flush=True)
    out=root/'03_분석결과'/'09_verified_upgrade'/'PULSE_pressure_reference_diagnostics.json'
    valid=[r for r in records if r['status']=='available']
    summary={'patients_requested':args.patients,'moduli_kpa':args.moduli,'cases':records,
        'available_n':len(valid),'unavailable_n':len(records)-len(valid),'not_clinical_validation':True,
        'solver_reproduction_error_reported':False,
        'median_held_out_pressure_field_interpolation_error':float(np.median([r['held_out_linear_prediction_relative_error'] for r in valid])) if valid else None}
    out.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('patients_requested','cases')},indent=2))


if __name__=='__main__':main()
