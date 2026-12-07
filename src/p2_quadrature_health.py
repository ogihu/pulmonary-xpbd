"""Offline full P2 quadrature check and a runtime risk monitor for the exported reduced model.

At a quadrature point the deformation gradient is affine in the reduced coordinates,
F(q) = I + sum_m q_m G_m, so det F is exact at any chosen point without the interior P2
nodes that are not exported to Unity.

Offline full-volume check: every P2 quadrature point at the selection states
(reduced static states 0..10 mmHg, 41 levels; all 240 steps of the 10-mmHg cycle).
Runtime monitor: the K points with the smallest Jacobian over the selection states.
The monitor is a risk indicator, not a full-volume inversion check and not an accuracy
measure. Inputs not used for point selection are split in two: K-selection inputs choose
the monitor size; final-test inputs are never used for any choice. All states are reduced-
model states, so these checks evaluate the monitor, not the FEM accuracy of those states.
Scope of every value: quadrature points only; positivity inside elements is not proven.
"""
import argparse,hashlib,json,struct
import numpy as np
from .p2_spatial_campaign import NEW
from .p2_fem import QuadraticStVK
from .nonlinear_reduced import step
from .p2_candidate_run import static_coordinates
from .patient_reduced import pressure_protocol

SCHEMA=20261101;DT,DAMPING,FIXTURE_STEP=1/240,5.,120
MONITOR_SIZES=(256,1024,4096,16384);RISK_THRESHOLDS=(.9,.8,.5);MISSED_JACOBIAN_TOLERANCE=.02
K_SELECTION=('slow_0.5s_ramps','staircase_max_rate','filtered_release_3.5mmHg')
FINAL_TEST=('sustained_0.6_plus_0.4_sin_1Hz_no_release','filtered_release_8.75mmHg','static_beyond_10mmHg_extrapolation')


from .file_hash import sha256_file as sha


def gradients(backend,phi,start,stop):
    """G[e,q,m,i,j]: derivative of F_ij at quadrature point q of element e with respect to q_m."""
    rank=phi.shape[1];cells=backend.cells[start:stop]
    grad=np.einsum('qnr,era->eqna',backend.derivatives,backend.gl[start:stop])
    return np.einsum('enim,eqnj->eqmij',phi.reshape(-1,3,rank)[cells],grad)


def determinant(f):
    return (f[...,0,0]*(f[...,1,1]*f[...,2,2]-f[...,1,2]*f[...,2,1])-f[...,0,1]*(f[...,1,0]*f[...,2,2]-f[...,1,2]*f[...,2,0])
        +f[...,0,2]*(f[...,1,0]*f[...,2,1]-f[...,1,1]*f[...,2,0]))


def full_volume(backend,phi,states,monitor_sets=(),chunk=2048,batch=48):
    """Per state: minimum over all quadrature points, its index, and the minimum over each monitor set."""
    nq=len(backend.weights);count=len(backend.cells)*nq;point_minimum=np.empty(count,dtype=np.float32)
    state_minimum=np.full(len(states),np.inf);state_argmin=np.zeros(len(states),dtype=np.int64)
    monitor_minimum=np.full((len(monitor_sets),len(states)),np.inf)
    membership=[np.zeros(count,dtype=bool) for _ in monitor_sets]
    for flag,points in zip(membership,monitor_sets):flag[points]=True
    for start in range(0,len(backend.cells),chunk):
        stop=min(start+chunk,len(backend.cells));g=gradients(backend,phi,start,stop);block=np.full(g.shape[:2],np.inf)
        for s in range(0,len(states),batch):
            j=determinant(np.eye(3)+np.einsum('sm,eqmij->seqij',states[s:s+batch],g)).reshape(len(states[s:s+batch]),-1)
            block=np.minimum(block,j.min(axis=0).reshape(block.shape));local=j.argmin(axis=1);value=j[np.arange(len(j)),local]
            better=value<state_minimum[s:s+batch];state_minimum[s:s+batch][better]=value[better]
            state_argmin[s:s+batch][better]=start*nq+local[better]
            for k,flag in enumerate(membership):
                inside=flag[start*nq:stop*nq]
                if inside.any():monitor_minimum[k,s:s+batch]=np.minimum(monitor_minimum[k,s:s+batch],j[:,inside].min(axis=1))
        point_minimum[start*nq:stop*nq]=block.ravel()
    return point_minimum,state_minimum,state_argmin,monitor_minimum


def trajectory(model,scales,rank):
    q=np.zeros(rank);v=q.copy();out=[]
    for scale in scales:q,v,_=step(q,v,scale,model,DT,DAMPING);out.append(q.copy())
    return np.asarray(out)


def ramp_schedule(levels,hold):
    """Piecewise-linear scale through `levels`, at the validated maximum rate (full range per 0.2 s)."""
    scales=[0.]
    for level in levels:
        while abs(level-scales[-1])>1e-12:scales.append(scales[-1]+np.clip(level-scales[-1],-DT/.2,DT/.2))
        scales.extend([level]*round(hold/DT))
    return scales[1:]


def held_out_inputs(model,rank):
    t=np.arange(1,round(3.12/DT)+1)*DT;ramp=np.minimum(t/.12,1.)*.6
    sustained=np.where(t<.12,ramp,.6+.4*np.sin(2*np.pi*(t-.12)))
    slow=[min(x/.5,1.) if x<.8 else max(1-(x-.8)/.5,0.) for x in np.arange(1,round(1.4/DT)+1)*DT]
    staircase=ramp_schedule([.35,.875,.5,1.,.2,.65],.15)
    cycles={f'filtered_release_{a}mmHg':[a/10*pressure_protocol(i*DT,'filtered_release') for i in range(1,241)] for a in (3.5,8.75)}
    sets={'sustained_0.6_plus_0.4_sin_1Hz_no_release':list(sustained),'slow_0.5s_ramps':slow,'staircase_max_rate':staircase,**cycles}
    states={};labels={}
    for name,scales in sets.items():
        if max(abs(np.diff(np.r_[0.,scales])))>DT/.2+1e-12:raise RuntimeError(name+' exceeds the validated transition rate')
        q=trajectory(model,scales,rank)[::2];states[name]=q;labels[name]={'steps':len(scales),'evaluated_every_n_steps':2}
    stress=[];q=np.zeros(rank)
    for scale in np.arange(1.25,3.01,.25):
        try:q=static_coordinates(model,scale,q);stress.append(q.copy())
        except RuntimeError:break
    if stress:states['static_beyond_10mmHg_extrapolation']=np.asarray(stress);labels['static_beyond_10mmHg_extrapolation']={'pressure_mmhg':[10*(1+.25*i) for i in range(1,len(stress)+1)]}
    return states,labels


def detection(full_min,monitor_min,argmin,points):
    gap=monitor_min-full_min;out={'maximum_missed_jacobian':float(gap.max()),'median_missed_jacobian':float(np.median(gap)),
        'states_with_full_minimum_inside_monitor':float(np.isin(argmin,points).mean()),'risk_detection':{}}
    for threshold in RISK_THRESHOLDS:
        risky=full_min<threshold
        if not risky.any():
            out['risk_detection'][str(threshold)]={'states_below_threshold':0,'evaluable':False,'result':'not evaluable: no state below threshold'}
            continue
        hit=monitor_min[risky]<threshold
        out['risk_detection'][str(threshold)]={'states_below_threshold':int(risky.sum()),'evaluable':True,'detected':int(hit.sum()),
            'missed':int((~hit).sum()),'maximum_gap_on_risky_states':float(gap[risky].max())}
    return out


def choose_size(rows):
    """Smallest K whose K-selection results miss no risky state and stay within the Jacobian tolerance."""
    for k in MONITOR_SIZES:
        ok=all(r[str(k)]['maximum_missed_jacobian']<=MISSED_JACOBIAN_TOLERANCE and
            all(d.get('missed',0)==0 for d in r[str(k)]['risk_detection'].values()) for r in rows)
        if ok:return k,True
    return MONITOR_SIZES[-1],False


def locations(patient,pipeline_tag=None):
    """Input and output paths: the published case layout, or a patient-pipeline folder exported to the Unity candidate folder."""
    tag=f'patient{patient}';models=NEW.parent.parent/'PulseOrganSim'/'Assets'/'Models'
    if pipeline_tag is None:
        return {'candidate':NEW/f'{tag}_P2_candidate_validation.json','level':lambda level:NEW/f'{tag}_P2_level{level}.npz',
            'model':NEW/f'{tag}_P2_reduced_candidate.npz','export':NEW/f'{tag}_P2_runtime_export.json','models':models,
            'result':NEW/f'{tag}_P2_quadrature_health.json'}
    folder=NEW/'patient_pipeline'/pipeline_tag
    return {'candidate':folder/'P2_candidate_validation.json','level':lambda level:folder/f'P2_level{level}.npz',
        'model':folder/'P2_reduced_candidate.npz','export':folder/'P2_runtime_export.json',
        'models':NEW.parent.parent/'PulseXPBD_Standalone'/'P2Candidate','result':folder/'P2_quadrature_health.json'}


def run(patient=52,exported_points=None,pipeline_tag=None):
    where=locations(patient,pipeline_tag);candidate=json.loads(where['candidate'].read_text(encoding='utf-8'))
    level=where['level'](candidate['spatial_reference_level']);model_path=where['model']
    if candidate.get('passed') is not True or candidate['model_sha256']!=sha(model_path) or candidate['source_reference_sha256']!=sha(level):
        raise RuntimeError('Inputs differ from the validated candidate')
    exported=json.loads(where['export'].read_text(encoding='utf-8'))
    if exported.get('model_sha256')!=candidate['model_sha256']:raise RuntimeError('Runtime export is not of the validated model')
    if pipeline_tag is not None and exported.get('passed') is not True:raise RuntimeError('Pipeline export gate did not pass')
    with np.load(level) as data:args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
    backend=QuadraticStVK(*args,defer_runtime_buffers=True);nq=len(backend.weights)
    with np.load(model_path) as data:phi=data['shapes'];model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    rank=phi.shape[1];selection=[];q=np.zeros(rank)
    for scale in np.linspace(0,1,41):
        q=static_coordinates(model,scale,q) if scale>0 else np.zeros(rank);selection.append(q.copy())
    selection=np.vstack((selection,trajectory(model,[pressure_protocol(i*DT,'filtered_release') for i in range(1,241)],rank)))
    point_minimum,selection_minimum,_,_=full_volume(backend,phi,selection)
    order=np.argsort(point_minimum);sets=[order[:k] for k in MONITOR_SIZES]
    held,labels=held_out_inputs(model,rank);evaluation={}
    if not set(K_SELECTION)<=set(held)<=set(K_SELECTION)|set(FINAL_TEST) or FINAL_TEST[0] not in held:
        raise RuntimeError('Held-out inputs are not split exactly')
    for name,states in held.items():
        _,full_min,argmin,monitor_min=full_volume(backend,phi,states,sets)
        evaluation[name]={**labels[name],'role':'K selection' if name in K_SELECTION else 'final test (not used for any choice)',
            'states_evaluated':len(states),'full_volume_minimum_jacobian':float(full_min.min()),
            'monitor':{str(k):detection(full_min,values,argmin,points) for k,points,values in zip(MONITOR_SIZES,sets,monitor_min)}}
    rule_k,rule_met=choose_size([evaluation[n]['monitor'] for n in K_SELECTION])
    if exported_points is None:exported_points=rule_k
    chosen=order[:exported_points];element,point=np.divmod(chosen,nq)
    selected=np.stack([gradients(backend,phi,int(e),int(e)+1)[0,p] for e,p in zip(element,point)])
    fixture=float(determinant(np.eye(3)+np.einsum('m,kmij->kij',selection[41+FIXTURE_STEP-1],selected)).min())
    models=where['models'];signature=(models/f'PatientP2_{patient:02d}.bytes').read_bytes()[36:100]
    if signature.decode('ascii')!=exported['problem_sha256']:raise RuntimeError('Exported model signature differs')
    path=models/f'PatientP2_{patient:02d}.p2health.bytes'
    with path.open('wb') as f:
        f.write(struct.pack('<3i',SCHEMA,exported_points,rank));f.write(signature)
        f.write(np.ascontiguousarray(selected,dtype='<f8').tobytes());f.write(element.astype('<i4').tobytes());f.write(point.astype('<i4').tobytes())
        f.write(struct.pack('<idd',FIXTURE_STEP,fixture,float(point_minimum.min())))
    result={'patient_id':patient,'model_sha256':candidate['model_sha256'],'problem_sha256':exported['problem_sha256'],
        'quadrature_points':int(len(point_minimum)),
        'offline_full_volume_check':{'states':'reduced static 0..10 mmHg (41) and 240 steps of the 10-mmHg filtered_release cycle',
            'minimum_jacobian':float(point_minimum.min()),'static_minimum_by_level':[float(x) for x in selection_minimum[:41]],
            'dynamic_minimum':float(selection_minimum[41:].min()),'scope':'P2 quadrature points; listed states only'},
        'runtime_monitor':{'role':'risk monitor; not a full-volume inversion check; not an accuracy measure',
            'selection':'smallest offline Jacobian over the selection states','exported_points':exported_points,
            'distinct_elements':int(len(np.unique(element))),'fixture_step':FIXTURE_STEP,'fixture_monitor_minimum_jacobian':fixture,
            'binary':path.name,'binary_sha256':sha(path)},
        'monitor_size_choice':{'rule':f'smallest K with no missed risky state and maximum missed Jacobian <= {MISSED_JACOBIAN_TOLERANCE} on K-selection inputs',
            'inputs':list(K_SELECTION),'rule_k':rule_k,'rule_met':rule_met,'exported_k':exported_points,
            'runtime_cost':'measured separately in Unity; not part of this rule'},
        'final_test':{n:{'risk_detection':evaluation[n]['monitor'][str(exported_points)]['risk_detection'],
            'maximum_missed_jacobian':evaluation[n]['monitor'][str(exported_points)]['maximum_missed_jacobian'],
            'full_volume_minimum_jacobian':evaluation[n]['full_volume_minimum_jacobian']} for n in FINAL_TEST if n in evaluation}
            if str(exported_points) in evaluation[FINAL_TEST[0]]['monitor'] else 'exported K not among evaluated sizes',
        'held_out_detection':evaluation,
        'held_out_note':'Reduced-model states: evaluates the monitor, not FEM accuracy. Beyond-10-mmHg states are extrapolations used only to stress the monitor.'}
    where['result'].write_text(json.dumps(result,indent=2),encoding='utf-8');return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=52);p.add_argument('--exported-points',type=int,default=None)
    p.add_argument('--pipeline-tag',help='read a patient-pipeline folder and write next to its exported candidate')
    a=p.parse_args();print(json.dumps(run(a.patient,a.exported_points,a.pipeline_tag),indent=2),flush=True)


if __name__=='__main__':main()
