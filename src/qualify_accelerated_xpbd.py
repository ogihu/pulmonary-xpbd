"""Same fixture, no material retuning; local acceleration and global fallback are separate."""
import gc,json,time
import numpy as np
from scipy.sparse.linalg import cg
import pyamg
from .verified_linear import prepare
from .accelerated_xpbd import solve
from .low_memory_preconditioner import build
from .fem_discretization import rigid_modes
from .fair_solver_benchmark import metrics
from .extended_reference_run import EXT
from .p2_spatial_campaign import NEW


def run(patient):
    fixture=dict(np.load(EXT/f'fair_linear_patient_{patient:02d}_fixture.npz'))
    p,t,mask=fixture['rest'],fixture['tets'],fixture['fixed'];dt=1/240
    system=prepare(p,t,206000.,.45,1000.,np.repeat(mask[:,None],3,axis=1))
    predictor=dt**2*system.inverse_mass*fixture['force']
    actual,control=solve(system,predictor,dt,rtol=1e-4,max_sweeps=4096,max_seconds=600,depth=5,block=4)
    assessment=metrics(actual.reshape(-1,3),fixture,system)
    result={'patient_id':patient,'linear_only':True,'local_acceleration':dict(control,**assessment),'global_fallback_used':not assessment['accuracy_gate_pass'],
        'default_runtime_changed':False,'material_or_compliance_retuned':False,'global_KKT_is_implicit_FEM_equivalent':True,
        'timing_condition':'concurrent_P2_spatial_reference_accuracy_qualification','speedup_claimed':False}
    if not assessment['accuracy_gate_pass']:
        start=time.perf_counter();matrix,nodes,_=build(p,t,mask,dt=dt);free=(nodes[:,None]*3+np.arange(3)).ravel()
        hierarchy=pyamg.smoothed_aggregation_solver(matrix,B=rigid_modes(p[nodes]),max_coarse=100,symmetry='symmetric')
        setup=time.perf_counter()-start;start=time.perf_counter();value,info=cg(matrix,fixture['force'][free],M=hierarchy.aspreconditioner(),rtol=1e-9,atol=0,maxiter=10000)
        field=np.zeros_like(p);field.ravel()[free]=value
        result['global_KKT_fallback']={'solver_info':int(info),'setup_seconds':setup,'solve_seconds':time.perf_counter()-start,**metrics(field,fixture,system)}
    result['accuracy_policy_passed']=assessment['accuracy_gate_pass'] or (result.get('global_KKT_fallback',{}).get('accuracy_gate_pass') and result['global_KKT_fallback']['solver_info']==0)
    NEW.mkdir(exist_ok=True);(NEW/f'patient_{patient:02d}_XPBD_acceleration.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('patient_id','global_fallback_used','accuracy_policy_passed')}),flush=True);return result


if __name__=='__main__':
    for patient in (9,15):run(patient);gc.collect()
