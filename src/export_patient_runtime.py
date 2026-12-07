"""Export the exact shared patient operator, not fitted animation or reduced modes."""
from pathlib import Path
import json
import struct
import numpy as np
import yaml
from .patient_problem import PATIENT_BASELINE
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh
from .coupled_xpbd import CoupledLinearXPBD


def main():
    code=Path(__file__).resolve().parents[1];root=code.parent
    out=root/'03_분석결과'/'09_verified_upgrade'
    profile=json.loads((out/'population_profile.json').read_text(encoding='utf-8'))
    patient=profile['development_stratum_medoids']['pediatric']
    data=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(data,patient);system,force,contract=PATIENT_BASELINE.build(mesh)
    solver=CoupledLinearXPBD(system,PATIENT_BASELINE.dt_seconds)
    matrix=solver.matrix.tocsr();matrix.sort_indices()
    faces=np.concatenate([mesh.tets[:,s] for s in ([0,2,1],[0,1,3],[1,2,3],[2,0,3])])
    _,idx,count=np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
    chosen=idx[count==1]
    parents=np.tile(mesh.rest_points_m[mesh.tets].mean(axis=1),(4,1))[chosen]
    faces=faces[chosen].copy()
    points=mesh.rest_points_m[faces]
    reverse=np.einsum('ij,ij->i',np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),points.mean(axis=1)-parents)<0
    faces[reverse]=faces[reverse][:,[0,2,1]]
    # Three matched dynamic increments, including an external nodal force.
    free_node=int(solver.free[0]//3);contact=np.zeros_like(force);contact[free_node,0]=-.001
    u=np.zeros_like(force);v=u.copy()
    for scale,extra in ((.5,0),(1,1),(.25,0)):
        u,v=solver.step(u,v,force*scale+contact*extra,retention=.95)
    model=root/'PulseOrganSim'/'Assets'/'Models';model.mkdir(exist_ok=True)
    path=model/'PatientRuntime.bytes'
    with path.open('wb') as f:
        f.write(struct.pack('<6i2d',20261026,patient,len(mesh.rest_points_m),len(solver.free),matrix.nnz,len(faces)*3,solver.dt,.95))
        signature=contract['problem_sha256'].encode('ascii');f.write(signature)
        for array,dtype in ((mesh.rest_points_m,'<f8'),(faces,'<i4'),(solver.free,'<i4'),
                            (matrix.indptr,'<i4'),(matrix.indices,'<i4'),(matrix.data,'<f8'),
                            (solver.mass_dt,'<f8'),(force.ravel()[solver.free],'<f8'),
                            (u.ravel()[solver.free],'<f8')):
            f.write(np.asarray(array,dtype=dtype).tobytes())
        f.write(struct.pack('<i',free_node))
    import hashlib
    report={'patient_id':patient,'selection':'development_pediatric_geometry_medoid',
            'problem_contract':contract,'binary_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'nodes':len(mesh.rest_points_m),'free_dofs':len(solver.free),
            'fixture_steps':3,'fixture_contact_force_n':-.001,
            'patient_realtime_verified':False,'scope':'full_linear_operator_not_PULSE_equivalence'}
    (out/'patient_runtime_export.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
