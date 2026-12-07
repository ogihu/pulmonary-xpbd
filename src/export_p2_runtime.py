"""Export the validated P2 reduced candidate in the existing Unity nonlinear schema.

Only corner nodes and boundary mid-edge nodes are exported. P2 fields are
nodal, so these displacements are exact reconstructions of the reduced field.
The Unity geometry check uses linear corner sub-tetrahedra; it is a proxy for
the P2 quadrature Jacobian, which is reported separately when computed.
"""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
from .project import CODE
from .p2_spatial_campaign import NEW
from .p2_elements import PAIRS
from .nonlinear_reduced import step,physics_recipe_digest
from .patient_reduced import pressure_protocol
from .vtk_loader import _oriented_boundary_faces

SCHEMA,HEALTH_SCHEMA,PARITY_SCHEMA=20261028,20261030,20261031
DT,DAMPING,FIXTURE_STEP=1/240,5.,120
PARITY_STEPS=(60,120,180)


from .file_hash import sha256_file as sha


def validation_gate(patient):
    from .p2_candidate_run import candidate_digest
    record=json.loads((NEW/f'patient{patient}_P2_candidate_validation.json').read_text(encoding='utf-8'))
    model=NEW/f'patient{patient}_P2_reduced_candidate.npz';level=NEW/f"patient{patient}_P2_level{record.get('spatial_reference_level')}.npz"
    problems=[]
    if record.get('state')!='complete' or record.get('passed') is not True:problems.append('candidate validation not passed')
    if record.get('implementation_sha256')!=candidate_digest():problems.append('candidate code changed after validation')
    if not model.exists() or record.get('model_sha256')!=sha(model):problems.append('reduced model changed after validation')
    if not level.exists() or record.get('source_reference_sha256')!=sha(level):problems.append('spatial reference changed after validation')
    if problems:raise RuntimeError('; '.join(problems))
    return record,model,level


def surface(corner_rest,corner_tets,cells):
    """Split each oriented boundary P2 face into four triangles that share its orientation."""
    ncorner=len(corner_rest);boundary=_oriented_boundary_faces(corner_rest,corner_tets)
    edges=np.sort(cells[:,:4][:,PAIRS],axis=-1).reshape(-1,2);keys=edges[:,0]*ncorner+edges[:,1]
    keys,first=np.unique(keys,return_index=True);mids=cells[:,4:].reshape(-1)[first]
    def mid(a,b):
        lo,hi=np.minimum(a,b),np.maximum(a,b);index=np.searchsorted(keys,lo*ncorner+hi)
        if not np.array_equal(keys[index],lo*ncorner+hi):raise RuntimeError('Boundary edge without P2 midpoint')
        return mids[index]
    a,b,c=boundary.T;ab,bc,ca=mid(a,b),mid(b,c),mid(c,a)
    triangles=np.stack([np.c_[a,ab,ca],np.c_[ab,b,bc],np.c_[ca,bc,c],np.c_[ab,bc,ca]],axis=1).reshape(-1,3)
    used=np.unique(np.r_[ab,bc,ca]);nodes=np.r_[np.arange(ncorner),used]
    remap=np.full(int(max(nodes.max(),triangles.max()))+1,-1,dtype=np.int64);remap[nodes]=np.arange(len(nodes))
    return nodes,remap[triangles],len(boundary)


def corner_inverse(corner_rest,corner_tets):
    dm=np.stack([corner_rest[corner_tets[:,i]]-corner_rest[corner_tets[:,0]] for i in (1,2,3)],axis=2)
    return np.linalg.inv(dm)


def corner_minimum_jacobian(displacement,corner_tets,inverse):
    du=np.stack([displacement[corner_tets[:,i]]-displacement[corner_tets[:,0]] for i in (1,2,3)],axis=2)
    return float(np.linalg.det(np.eye(3)+du@inverse).min())


def read_back(path,health):
    """Mirror the C# reader checks so a malformed file fails here, not in Unity."""
    data=Path(path).read_bytes();schema,patient,nodes,rank,ntri=struct.unpack_from('<5i',data,0);offset=36+64
    if schema!=SCHEMA or not (1<=rank<=32) or ntri%3:raise RuntimeError('Exported header invalid')
    triangles=np.frombuffer(data,'<i4',ntri,offset+nodes*24)
    if triangles.min()<0 or triangles.max()>=nodes:raise RuntimeError('Exported surface index invalid')
    expected=offset+nodes*24+ntri*4+8*(nodes*3*rank+rank*rank+rank**3+rank**4+rank+rank*rank+rank**3+240*rank)
    if expected!=len(data):raise RuntimeError('Exported byte count mismatch')
    blob=Path(health).read_bytes();hs,hn,elements=struct.unpack_from('<3i',blob,0)
    if hs!=HEALTH_SCHEMA or hn!=nodes or len(blob)!=12+64+elements*16+elements*72+12:raise RuntimeError('Health byte count mismatch')
    if blob[12:76]!=data[36:100]:raise RuntimeError('Health/model signature mismatch')
    return {'nodes':nodes,'rank':rank,'triangles':ntri//3,'health_elements':elements}


def export(patient,output,record=None,model_path=None,level_path=None):
    with np.load(level_path) as data:
        corner_rest,corner_tets,cells,rest,fixed=(data[k] for k in ('corner_rest','corner_tets','cells','rest','fixed'))
    if not np.array_equal(rest[:len(corner_rest)],corner_rest):raise RuntimeError('P2 corner nodes are not first')
    nodes,triangles,boundary_faces=surface(corner_rest,corner_tets,cells)
    with np.load(model_path) as data:
        full_shapes=data['shapes'].reshape(len(rest),3,-1)
        fixed_shape_maximum=float(np.abs(full_shapes[fixed]).max());shape_maximum=float(np.abs(full_shapes).max())
        shapes=full_shapes[nodes].reshape(len(nodes)*3,-1).copy();del full_shapes
        model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    if fixed_shape_maximum!=0.:raise RuntimeError('Reduced basis moves fixed end nodes')
    extent=float(np.ptp(rest,axis=0).max())
    if not 1e-3<extent<1.:raise RuntimeError('Geometry extent is not in metres')
    rank=shapes.shape[1];points=rest[nodes].copy();exported_fixed=fixed[nodes];del rest,cells
    q=np.zeros(rank);v=q.copy();trace=[];velocities=[]
    for index in range(1,241):
        q,v,_=step(q,v,pressure_protocol(index*DT,'filtered_release'),model,DT,DAMPING);trace.append(q.copy());velocities.append(v.copy())
    trace=np.asarray(trace);velocities=np.asarray(velocities);inverse=corner_inverse(corner_rest,corner_tets)
    peak_step=int(np.argmax([np.abs(shapes@x).max() for x in trace[::4]]))*4
    peak_displacement=float(np.linalg.norm((shapes@trace[peak_step]).reshape(-1,3),axis=1).max())
    expected_min_j=corner_minimum_jacobian((shapes@trace[FIXTURE_STEP-1]).reshape(-1,3),corner_tets,inverse)
    metadata={'constitutive':'StVK','element':'P2_quadratic_tetrahedra','pressure':'current_area_follower','boundary':'end_xyz_fixed',
        'initial_stress':'zero','young_pa':206000.,'poisson':.45,'density_kg_m3':1000.,'dt_seconds':DT,'damping_rate_per_second':DAMPING,
        'pressure_range_mmhg':[0,10],'pressure_transition_seconds':.2,'training_pressures_mmhg':[1,2.5,5,7.5,10],
        'exported_nodes':'all_corner_nodes_plus_boundary_midedge_nodes','health_check':'linear_corner_subtetrahedra_proxy'}
    digest=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()+points.tobytes()+shapes.tobytes()).hexdigest()
    output.mkdir(parents=True,exist_ok=True);path=output/f'PatientP2_{patient:02d}.bytes';health=path.with_suffix('.health.bytes')
    with path.open('wb') as f:
        f.write(struct.pack('<5i2d',SCHEMA,patient,len(points),rank,triangles.size,DT,DAMPING));f.write(digest.encode('ascii'))
        for array,dtype in ((points,'<f8'),(triangles,'<i4'),(shapes,'<f8'),*[(model[k],'<f8') for k in ('k','cubic','quartic','f0','f1','f2')],(trace,'<f8')):
            f.write(np.ascontiguousarray(array,dtype=dtype).tobytes())
    with health.open('wb') as f:
        f.write(struct.pack('<3i',HEALTH_SCHEMA,len(points),len(corner_tets)));f.write(digest.encode('ascii'))
        f.write(np.ascontiguousarray(corner_tets,dtype='<i4').tobytes());f.write(np.ascontiguousarray(inverse,dtype='<f8').tobytes())
        f.write(struct.pack('<id',FIXTURE_STEP,expected_min_j))
    parity=path.with_suffix('.parity.bytes')
    with parity.open('wb') as f:
        f.write(struct.pack('<5i',PARITY_SCHEMA,len(points),rank,240,len(PARITY_STEPS)));f.write(digest.encode('ascii'))
        f.write(np.asarray(PARITY_STEPS,dtype='<i4').tobytes())
        for array in (trace,velocities,*[shapes@trace[s-1] for s in PARITY_STEPS],*[shapes@velocities[s-1] for s in PARITY_STEPS]):
            f.write(np.ascontiguousarray(array,dtype='<f8').tobytes())
    layout=read_back(path,health)
    return {'problem_sha256':digest,'binary_sha256':sha(path),'health_binary_sha256':sha(health),'parity_binary_sha256':sha(parity),
        'binary_MB':path.stat().st_size/2**20,'parity_steps':list(PARITY_STEPS),
        'checks':{'fixed_P2_nodes':int(fixed.sum()),'fixed_exported_nodes':int(exported_fixed.sum()),
            'maximum_basis_magnitude_at_fixed_nodes':fixed_shape_maximum,'maximum_basis_magnitude':shape_maximum,
            'length_unit':'m','geometry_extent_m':extent,'reduced_peak_step':peak_step+1,
            'reduced_peak_nodal_displacement_m':peak_displacement,'pressure_unit':'scale 0..1 of 10 mmHg increment',
            'time_unit':'s','dt_s':DT},
        'health_MB':health.stat().st_size/2**20,'patient_id':patient,'rank':rank,'physics':metadata,**layout,
        'corner_nodes':len(corner_rest),'boundary_midedge_nodes':len(nodes)-len(corner_rest),'boundary_P2_faces':boundary_faces,
        'fixture_step':FIXTURE_STEP,'fixture_corner_proxy_minimum_jacobian':expected_min_j,'physics_recipe_sha256':physics_recipe_digest(),
        'model_sha256':sha(model_path),'validation_implementation_sha256':(record or {}).get('implementation_sha256'),
        'clinical_validation':False,'contact_implemented':False}


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=52)
    p.add_argument('--dry-run',type=Path,help='Write a format check to this folder without the validation gate; never publishable')
    a=p.parse_args()
    if a.dry_run:
        model=NEW/f'patient{a.patient}_P2_reduced_candidate.npz';level=NEW/f'patient{a.patient}_P2_level1.npz'
        report=export(a.patient,a.dry_run,None,model,level);report.update(passed=False,dry_run_not_validated=True)
        (a.dry_run/f'patient{a.patient}_P2_runtime_export_dry_run.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    else:
        record,model,level=validation_gate(a.patient)
        report=export(a.patient,CODE.parent/'PulseOrganSim'/'Assets'/'Models',record,model,level);report.update(passed=True)
        (NEW/f'patient{a.patient}_P2_runtime_export.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
