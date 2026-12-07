"""Small annular tube shared between Python and the Unity runtime."""
from pathlib import Path
import json
import numpy as np
from .verified_linear import prepare,reference_solve,implicit_step,residual


def tube(sectors=12,layers=3,inner=.010,thickness=.0016,length=.030):
    def node(z,r,s): return (z*2+r)*sectors+(s%sectors)
    points=np.array([[radius*np.cos(2*np.pi*s/sectors),radius*np.sin(2*np.pi*s/sectors),z]
        for z in np.linspace(-length/2,length/2,layers) for radius in (inner,inner+thickness) for s in range(sectors)])
    tets=[]; pressure=[]; outer=[]
    split=((0,1,2,6),(0,2,3,6),(0,3,7,6),(0,7,4,6),(0,4,5,6),(0,5,1,6))
    for z in range(layers-1):
        for s in range(sectors):
            h=[node(z,0,s),node(z,1,s),node(z,1,s+1),node(z,0,s+1),
               node(z+1,0,s),node(z+1,1,s),node(z+1,1,s+1),node(z+1,0,s+1)]
            tets.extend([[h[j] for j in t] for t in split])
            pressure.extend([[h[0],h[3],h[7]],[h[0],h[7],h[4]]])
            outer.extend([[h[1],h[5],h[6]],[h[1],h[6],h[2]]])
    # pressure triangles point radially outward (force direction, not solid boundary normal).
    pressure=np.array(pressure)
    for i,f in enumerate(pressure):
        a,b,c=points[f]; n=np.cross(b-a,c-a); centre=(a+b+c)/3; centre[2]=0
        if n@centre<0: pressure[i,[1,2]]=pressure[i,[2,1]]
    fixed=np.zeros_like(points,dtype=bool)
    fixed[:,2]=True
    fixed[np.isclose(np.abs(points[:,2]),length/2),:]=True
    return points,np.array(tets),fixed,pressure,np.array(outer)


def pressure_force(points,faces,pressure_pa):
    f=np.zeros_like(points)
    for face in faces:
        a,b,c=points[face]; force=pressure_pa*np.cross(b-a,c-a)/6
        np.add.at(f,face,force)
    return f


def main():
    from .vtk_loader import _oriented_boundary_faces
    from .modal_linear import prepare_modes,step as modal_step
    root=Path(__file__).resolve().parents[2]
    out=root/'03_분석결과'/'09_verified_upgrade';out.mkdir(parents=True,exist_ok=True)
    p,t,fixed,pressure,outer=tube()
    system=prepare(p,t,206000,.45,1000,fixed)
    unit=pressure_force(p,pressure,133.322368)
    f=unit*20
    ref=reference_solve(system,f)
    u=np.zeros_like(p);v=u.copy(); trace=[]
    for step in range(15000):
        u,v=implicit_step(system,u,v,f,.00002,64,.99)
        if step%20==0:
            r=residual(system,u,f)
            trace.append({'step':step+1,'force_residual':r})
            if r<1e-4: break
    rel=float(np.linalg.norm(u-ref)/np.linalg.norm(ref))
    result={'mode':'same_tet_linear_reference_pressure','nodes':len(p),'elements':len(t),
        'relative_displacement_rmse':rel,'force_residual_relative':residual(system,u,f),
        'steps':step+1,'iterations':64,'dt_seconds':.00002,
        'wall_thickness_m':.0016,'young_pa':206000,'reference_residual':residual(system,ref,f),
        'reference_pressure_mmhg':20,'prestress_assumed':False,'trace':trace,
        'passed':bool(rel<1e-3 and residual(system,u,f)<1e-3)}
    (out/'tube_same_mesh_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    # Flatten arrays exactly as the C# solver consumes them.
    payload={'rest':p.ravel().tolist(),'tet_dofs':system.dofs.ravel().tolist(),
        'constraint_rows':system.rows.ravel().tolist(),'inverse_mass':system.inverse_mass.tolist(),
        'force_per_mmhg':unit.ravel().tolist(),'triangles':_oriented_boundary_faces(p,t).ravel().tolist(),
        'node_count':len(p),'element_count':len(t),'dt_seconds':.00002,'iterations':64,
        'velocity_retention':.99,'baseline_pressure_mmhg':0.,'young_pa':206000,
        'material_source':'engineering_linear_reference_not_fitted_to_ovine_tissue',
        'validated':int(result['passed'])}
    values,shapes,mforce=prepare_modes(system,unit)
    payload.update(modal_count=len(values),modal_eigenvalues=values.tolist(),
        modal_shapes=shapes.ravel().tolist(),modal_force_per_mmhg=mforce.tolist(),
        modal_dt_seconds=.0001,modal_velocity_retention=float(.99**5),modal_truncated=False)
    (root/'PulseOrganSim'/'Assets'/'Models'/'VerifiedTubeModel.json').write_text(json.dumps(payload),encoding='utf-8')
    # Deterministic single-step fixture for independent Unity/Python agreement.
    fixture_u,fixture_v=implicit_step(system,np.zeros_like(p),np.zeros_like(p),f,.00002,64,.99)
    fixture={'displacement':fixture_u.ravel().tolist(),'velocity':fixture_v.ravel().tolist(),'pressure_mmhg':20.}
    seq=[20.+5*np.sin(i*.1) for i in range(50)]
    fu=np.zeros_like(p);fv=fu.copy()
    for value in seq:fu,fv=implicit_step(system,fu,fv,unit*value,.00002,64,.99)
    fixture['pressures_mmhg']=seq
    fixture['final_displacement']=fu.ravel().tolist()
    fixture['final_velocity']=fv.ravel().tolist()
    q=np.zeros(len(values));mv=q.copy()
    for value in seq:q,mv=modal_step(q,mv,value,values,mforce,.0001,.99**5)
    fixture['modal_final_displacement']=(shapes@q).tolist()
    fixture['modal_final_velocity']=(shapes@mv).tolist()
    fixture['modal_count']=len(values)
    # Independent dynamic FEM step with the same mass and timestep.
    q0=np.zeros(len(values))
    mq,mv=modal_step(q0,q0,20,values,mforce,.0001,.99**5)
    direct=reference_solve(system,f,dt=.0001)
    result['modal_single_step_vs_implicit_FEM_relative_error']=float(np.linalg.norm(shapes@mq-direct.ravel())/np.linalg.norm(direct))
    result['modal_count']=len(values);result['free_dofs']=int(system.free.sum());result['modal_truncated']=False
    (out/'tube_same_mesh_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (root/'PulseOrganSim'/'Assets'/'Models'/'VerifiedTubeFixture.json').write_text(json.dumps(fixture),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='trace'},indent=2))


if __name__=='__main__': main()
