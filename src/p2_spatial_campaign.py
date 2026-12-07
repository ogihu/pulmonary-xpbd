"""Nested P1 -> P2 -> refined P2 study; never substitute a failed baseline.

All comparisons use exact volume L2 on the nested polynomial fields. Acceptance
requires <1% at every tested pressure and a decreasing refinement change, with
at least three nested approximation spaces. This is evidence, not an error bound.
"""
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
from .project import OUT,CODE
from .extended_reference_run import EXT
from .p2_reference import QuadraticReference,prolong
from .p2_fem import QuadraticStVK
from .p2_elements import PAIRS
from .fem_discretization import refine
from .fast_fem_kernels import FastStVK
from .vtk_loader import MMHG_TO_PA

NEW=OUT.parent/'11_convergence_rebuild'
PRESSURES=(1.,2.5,5.,7.5,10.)


def implementation_digest():
    files=('p2_elements.py','p2_fem.py','p2_reference.py','low_memory_preconditioner.py','p2_spatial_campaign.py')
    return hashlib.sha256(b''.join((CODE/'src'/name).read_bytes() for name in files)).hexdigest()


def relative_change(backend,a,b):
    delta=a-b;md=backend.mass_action(delta,density=1.);ma=backend.mass_action(a,density=1.)
    return float(np.sqrt(max(float(np.sum(delta*md)),0.)/max(float(np.sum(a*ma)),1e-30)))


def embed_linear(backend,u):
    result=np.zeros_like(backend.rest);result[:len(u)]=u
    result[backend.cells[:,4:]]=.5*(u[backend.corners[:,PAIRS[:,0]]]+u[backend.corners[:,PAIRS[:,1]]])
    return result


def run(geometry,max_level=4,memory_budget_gb=8.):
    NEW.mkdir(exist_ok=True);tag='patient52' if geometry=='patient52' else 'tube'
    source_sha=hashlib.sha256((EXT/f'{tag}_mesh_level0.npz').read_bytes()).hexdigest()
    cached=NEW/f'{tag}_P2_spatial_convergence.json'
    if cached.exists():
        previous=json.loads(cached.read_text(encoding='utf-8'))
        if previous.get('passed') and previous.get('implementation_sha256')==implementation_digest() and previous.get('source_P1_sha256')==source_sha:
            return previous
    with np.load(EXT/f'{tag}_mesh_level0.npz') as source:
        rest,tets,faces,fixed,linear=(source[k] for k in ('rest','tets','faces','fixed','displacement'))
    linear_backend=FastStVK(rest,tets,faces);_,residual,j=linear_backend.evaluate(linear,10*MMHG_TO_PA)
    from .xpbd_solver import _add_pressure_forces
    external=np.zeros_like(rest);_add_pressure_forces(rest+linear,faces,10*MMHG_TO_PA,-1.,external);free=np.repeat(~fixed,3)
    initial_residual=float(np.linalg.norm(residual.ravel()[free])/np.linalg.norm(external.ravel()[free]))
    if initial_residual>2e-6 or j.min()<=0:raise RuntimeError('Existing P1 baseline does not satisfy the stated problem')
    del linear_backend,residual,j,external
    digest=implementation_digest();rows=[];previous_backend=None;previous_fields=None;started=time.perf_counter();last_change=None;passed=False
    path=NEW/f'{tag}_P2_spatial_convergence.json'
    result={'state':'running','geometry':geometry,'cases':rows,'passed':False,'implementation_sha256':digest,'source_P1_sha256':source_sha,
        'source_P1_force_residual':initial_residual,'material_unchanged':True,'pressure_area_unchanged':True,'fixed_end_boundary_unchanged':True,
        'error_norm':'exact volume L2 of nested displacement fields, using consistent quadratic mass',
        'tested_pressures_mmhg':list(PRESSURES),'threshold':.01,'asymptotic_error_bound_claimed':False,'ROM_publication_permitted':False}
    def save():path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    save()
    for level in range(max_level+1):
        if level:rest,tets,faces,fixed,_=refine(rest,tets,faces,fixed)
        # Conservative planning estimate; no automatic attempt at an unbounded mesh.
        estimated_nodes=2*len(rest)+len(tets)+len(faces)
        estimated_gb=(len(tets)*14*19*8+estimated_nodes*3500)/2**30
        if estimated_gb>memory_budget_gb:
            result.update(state='resource_limit',estimated_next_peak_GB=estimated_gb,memory_budget_GB=memory_budget_gb);save();break
        solver=QuadraticReference(rest,tets,faces,fixed);backend=solver.backend;fields=[];pressure_rows=[]
        for k,pressure in enumerate(PRESSURES):
            initial=prolong(previous_backend,previous_fields[k],backend) if previous_backend is not None else embed_linear(backend,linear)*(pressure/10)
            field,metrics=solver.solve(pressure*MMHG_TO_PA,initial=initial);fields.append(field)
            row={'pressure_mmhg':pressure,**metrics}
            if previous_backend is not None:row['relative_volume_L2_change']=relative_change(backend,field,initial)
            elif pressure==10.:row['relative_change_from_nested_P1']=relative_change(backend,field,embed_linear(backend,linear))
            pressure_rows.append(row);print(json.dumps({'geometry':geometry,'level':level,**row}),flush=True)
        maximum=max(r['relative_volume_L2_change'] for r in pressure_rows) if level else pressure_rows[-1]['relative_change_from_nested_P1']
        row={'level':level,'nodes':len(backend.rest),'elements':len(tets),'quadrature_points':len(tets)*14,
            'setup_seconds':solver.setup_seconds,'pressure_cases':pressure_rows,'maximum_refinement_change':maximum,
            'change_decreased':last_change is None or maximum<last_change,'estimated_peak_GB':estimated_gb}
        rows.append(row)
        np.savez_compressed(NEW/f'{tag}_P2_level{level}.npz',corner_rest=rest,corner_tets=tets,corner_faces=faces,corner_fixed=fixed,
            rest=backend.rest,cells=backend.cells,faces=backend.faces,fixed=backend.fixed,pressures=np.array(PRESSURES),displacements=np.asarray(fields),implementation_sha256=digest)
        passed=level>=1 and maximum<=.01 and row['change_decreased']
        result.update(passed=passed,ROM_publication_permitted=passed,current_level=level,maximum_refinement_change=maximum);save()
        previous_backend=backend;previous_fields=fields;last_change=maximum
        del solver;gc.collect()
        # Prolongation needs only connectivity, corner coordinates and the fields.
        # Do not retain old quadrature caches while allocating the next level.
        for name in ('fs','ss','jac','u','g','out','external','buffer'):
            if hasattr(previous_backend,name):delattr(previous_backend,name)
        if passed:result['state']='complete';save();break
    else:result['state']='refinement_limit'
    if implementation_digest()!=digest:raise RuntimeError('P2 implementation changed during convergence study')
    result.update(elapsed_wall_seconds=time.perf_counter()-started,passed=passed,ROM_publication_permitted=passed);save();return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--geometry',choices=('tube','patient52'),required=True);p.add_argument('--max-level',type=int,default=4);p.add_argument('--memory-budget-gb',type=float,default=8.)
    a=p.parse_args();result=run(a.geometry,a.max_level,a.memory_budget_gb);print(json.dumps({'geometry':a.geometry,'state':result['state'],'passed':result['passed']}),flush=True)


if __name__=='__main__':main()
