"""Select a development geometry by mesh size and topology, never solver error."""
import json
from pathlib import Path
import numpy as np
import yaml
from .project import CODE,OUT
from .project_paths import dataset_root,REFERENCE_COORDINATE_FILE
from .vtk_loader import build_xpbd_mesh


def run():
    config_path=CODE/'config_verified.yaml'
    config=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    root=dataset_root(config_path,config)
    profile=json.loads((OUT/'population_profile.json').read_text(encoding='utf-8'))
    geometry=json.loads((OUT/'geometry_load_audit.json').read_text(encoding='utf-8'))
    topology={row['patient_id']:row for row in geometry['cases']}
    counts=[]
    with (root/REFERENCE_COORDINATE_FILE).open(encoding='utf-8') as source:
        for patient,line in enumerate(source,1):
            values=np.fromstring(line,sep=' ')
            if len(values)%3:raise ValueError('Invalid reference coordinate count')
            counts.append(dict(patient_id=patient,nodes=len(values)//3))
    development=set(profile['development_ids'])
    candidates=[row for row in counts if row['patient_id'] in development
        and topology.get(row['patient_id'],{}).get('open_rims_only_on_fully_fixed_nodes') is True
        and topology[row['patient_id']].get('nonmanifold_edges')==0]
    candidates.sort(key=lambda row:(row['nodes'],row['patient_id']))
    assessments=[];selected=None
    for row in candidates:
        model=build_xpbd_mesh(root,row['patient_id'])
        lengths=np.sqrt(np.sum((model.rest_points_m[model.tets[:,1:]]-
            model.rest_points_m[model.tets[:,0,None]])**2,axis=2))
        quality=model.minimum_altitude_m/np.maximum(lengths.max(axis=1),1e-30)
        valid=bool(np.isfinite(quality).all() and quality.min()>1e-6)
        assessments.append(dict(**row,tets=len(model.tets),minimum_altitude_over_corner_edge=float(quality.min()),
            quality_5th_percentile=float(np.quantile(quality,.05)),quality_passed=valid))
        if valid:selected=assessments[-1];break
    result={'state':'selected' if selected else 'no_eligible_geometry','selected':selected,
        'rule':'development set; valid pressure-boundary topology; increasing node count; minimum altitude/corner-edge > 1e-6',
        'selection_used_solver_accuracy':False,'selection_used_runtime_outcomes':False,
        'representative_or_average_patient_claimed':False,'historical_development_split_is_retrospective':True,
        'ranked_candidates':candidates,'quality_assessments':assessments,
        'patient52_spatial_pass_preserved':True,'new_patient_spatial_or_temporal_passed':False}
    result['fewer_corner_nodes_than_patient52_available']=any(row['nodes']<next(r['nodes'] for r in counts if r['patient_id']==52) for row in candidates)
    output=OUT.parent/'11_convergence_rebuild'/'fallback_geometry_selection.json'
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    result=run();print(json.dumps(result['selected']),flush=True)
