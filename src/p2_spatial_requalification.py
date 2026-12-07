"""Recheck stored spatial fields after storage/preconditioner refactoring.

Never rewrites the accepted historical report or its displacement artifacts.
Recomputes both coarse/fine physical residuals and their volume-norm change.
This is a source-currency bridge, not a new continuum-error bound.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np
from .p2_chunked_state import ChunkedQuadraticStVK
from .p2_dynamic import CachedConsistentMass
from .p2_reference import prolong
from .p2_spatial_campaign import NEW,implementation_digest,relative_change
from .vtk_loader import MMHG_TO_PA


def file_hash(path):
    with path.open('rb') as source:return hashlib.file_digest(source,'sha256').hexdigest()


def bridge_digest():
    root=Path(__file__).parent
    return hashlib.sha256((implementation_digest()+''.join(file_hash(root/name) for name in
        ('p2_spatial_requalification.py','p2_chunked_state.py','p2_dynamic.py'))).encode()).hexdigest()


def accepted_spatial(record,directory=NEW):
    if record.get('state')!='complete' or record.get('passed') is not True:return False
    if record.get('implementation_sha256')==implementation_digest():return True
    path=directory/'patient52_P2_spatial_requalification.json'
    try:bridge=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return False
    artifacts=bridge.get('artifact_sha256',{})
    return bool(bridge.get('state')=='complete' and bridge.get('passed') is True
        and bridge.get('implementation_sha256')==bridge_digest()
        and bridge.get('historical_implementation_sha256')==record.get('implementation_sha256')
        and bridge.get('source_record_sha256')==file_hash(directory/'patient52_P2_spatial_convergence.json')
        and len(artifacts)==2 and all((directory/name).exists() and file_hash(directory/name)==sha for name,sha in artifacts.items()))


def run():
    source=NEW/'patient52_P2_spatial_convergence.json'
    historical=json.loads(source.read_text(encoding='utf-8'))
    if historical.get('passed') is not True or historical.get('current_level',0)<1:
        raise RuntimeError('Historical nested spatial pass is required')
    level=historical['current_level'];paths=[NEW/f'patient52_P2_level{i}.npz' for i in (level-1,level)]
    result={'state':'running','passed':False,'implementation_sha256':bridge_digest(),
        'historical_implementation_sha256':historical['implementation_sha256'],
        'source_record_sha256':file_hash(source),'artifact_sha256':{p.name:file_hash(p) for p in paths},
        'historical_report_modified':False,'threshold':.01,'force_rtol':1e-7,'force_atol_N':1e-12,
        'continuum_error_bound_claimed':False,'dynamic_spatial_convergence_claimed':False,'checks':[]}
    output=NEW/'patient52_P2_spatial_requalification.json'
    def save():output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    save();started=time.perf_counter();backends=[];fields=[];pressure_arrays=[]
    try:
        for path in paths:
            with np.load(path) as data:
                b=ChunkedQuadraticStVK(*(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed')))
                fields.append(data['displacements']);pressure_arrays.append(data['pressures'])
            b.mass_action=CachedConsistentMass(b);backends.append(b)
        pressures=np.array([1.,2.5,5.,7.5,10.])
        if not all(np.array_equal(values,pressures) for values in pressure_arrays):
            raise RuntimeError('Historical pressure protocols differ')
        coarse,fine=backends
        for index,pressure in enumerate(pressures):
            residuals=[];minimum=1.
            for b,values in zip(backends,fields):
                _,g,j=b.evaluate(values[index],pressure*MMHG_TO_PA)
                free=np.repeat(~b.fixed,3);absolute=float(np.linalg.norm(g.ravel()[free]))
                denominator=max(float(np.linalg.norm(b.external.ravel()[free])),1e-8)
                residuals.append(dict(relative=absolute/denominator,absolute_N=absolute))
                minimum=min(minimum,float(j.min()))
            difference=relative_change(fine,fields[1][index],prolong(coarse,fields[0][index],fine))
            ok=difference<=.01 and minimum>0 and all(r['relative']<=1e-7 or r['absolute_N']<=1e-12 for r in residuals)
            result['checks'].append(dict(pressure_mmhg=float(pressure),refinement_change=difference,
                residuals=residuals,minimum_jacobian=minimum,passed=ok));save()
            print(json.dumps(result['checks'][-1]),flush=True)
        if bridge_digest()!=result['implementation_sha256']:raise RuntimeError('Source changed during spatial requalification')
        result.update(state='complete',passed=len(result['checks'])==5 and all(row['passed'] for row in result['checks']),
            elapsed_seconds=time.perf_counter()-started);save()
    except BaseException as exc:
        result.update(state='failed',error=str(exc));save();raise
    return result


if __name__=='__main__':print(json.dumps({'passed':run()['passed']}),flush=True)
