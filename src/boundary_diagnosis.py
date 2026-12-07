"""Diagnose free pressure rims against geometry and published FEM motion.

No end nodes are added, holes filled, or cases removed based on solver errors.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json,re
import numpy as np
import yaml
from scipy.spatial import cKDTree
from .project_paths import dataset_root,FEM_VTK_FOLDER
from .vtk_loader import build_xpbd_mesh,read_unstructured_grid,grid_points_m


def main():
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade'
    root=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    reports=[]
    for patient in (3,28):
        mesh=build_xpbd_mesh(root,patient);counts=Counter()
        for a,b,c in mesh.pressure_triangles:
            for edge in ((a,b),(b,c),(c,a)):counts[tuple(sorted(map(int,edge)))]+=1
        edges=[e for e,count in counts.items() if count==1 and not np.all(mesh.fixed_mask[list(e)])]
        nodes=np.array(sorted({n for edge in edges for n in edge if not mesh.fixed_mask[n]}),dtype=int)
        maxmotion=np.zeros(len(nodes));maxaxes=np.zeros((len(nodes),3));fields=[];fixedmax=[]
        paths=sorted((root/FEM_VTK_FOLDER).glob(f'*/압력_*mmHg/PATIENT_{patient:02d}_*.vtk'))
        # Deterministic material/pressure coverage, not selected by agreement.
        selected=[p for p in paths if any(f'MODULUS_{e}_' in p.name for e in (206,350,1640))]
        for path in selected:
            displacement=grid_points_m(read_unstructured_grid(path))-mesh.rest_points_m
            maxmotion=np.maximum(maxmotion,np.linalg.norm(displacement[nodes],axis=1));maxaxes=np.maximum(maxaxes,np.abs(displacement[nodes]))
            fixedmax.append(float(np.linalg.norm(displacement[mesh.fixed_mask],axis=1).max()));fields.append(path.name)
        distances,nearest=cKDTree(mesh.rest_points_m[mesh.fixed_mask]).query(mesh.rest_points_m[nodes])
        rows=[{'node_index':int(node),'maximum_source_displacement_m':float(maxmotion[i]),
               'maximum_source_displacement_per_axis_m':maxaxes[i].tolist(),'nearest_tagged_fixed_node_distance_mm':float(distances[i]*1000),
               'zero_motion_in_all_examined_fields':bool(maxmotion[i]<=1e-12)} for i,node in enumerate(nodes)]
        reports.append({'patient_id':patient,'free_pressure_rim_edges':edges,'free_rim_nodes':rows,
                        'source_fields_examined':fields,'source_field_n':len(fields),'tagged_end_max_motion_m':max(fixedmax,default=None),
                        'fixed_mask_modified':False,'case_excluded':False,
                        'interpretation':'Source motion plus endpoint distance are diagnostics, not automatic proof of the authors boundary conditions.'})
    result={'cases':reports,'pressure_rims_repaired':False,'source_solver_boundary_definition_available':False}
    (out/'pressure_boundary_diagnosis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
