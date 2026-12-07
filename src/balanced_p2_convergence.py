"""Quality-balanced P2 h-refinement on exactly the same eight-sided tube domain."""
import gc,hashlib,json,time
import numpy as np
from .project import CODE
from .p2_spatial_campaign import NEW,implementation_digest,PRESSURES
from .p2_reference import QuadraticReference
from .p2_elements import tetra_rule
from .balanced_tube_mesh import mesh,interpolate,comparison,comparison_rule
from .vtk_loader import MMHG_TO_PA


def digest():
    return hashlib.sha256((implementation_digest()+''.join(hashlib.sha256((CODE/'src'/p).read_bytes()).hexdigest()
        for p in ('balanced_tube_mesh.py','balanced_p2_convergence.py'))).encode()).hexdigest()


def run():
    NEW.mkdir(exist_ok=True);path=NEW/'tube_balanced_P2_convergence.json';code=digest()
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        if old.get('passed') and old.get('implementation_sha256')==code:return old
    result={'state':'running','passed':False,'implementation_sha256':code,'domain':'original_eight_sided_annular_prism',
        'material_or_boundary_retuned':False,'threshold':.01,'quadrature_comparison_tolerance_absolute':.0001,
        'continuum_error_bound_claimed':False,'cases':[],'ROM_publication_permitted':False}
    def save():path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    save();previous=None;fields=None;old_parameters=None;last=None;volume0=area0=None
    for level,parameters in enumerate(((4,1,12),(8,2,24),(16,4,48),(32,6,96))):
        result.update(active_level=level,active_parameters=parameters);save()
        rest,tets,faces,fixed=mesh(*parameters);solver=QuadraticReference(rest,tets,faces,fixed);b=solver.backend
        volume=float(b.volume.sum());area=float(np.linalg.norm(np.cross(rest[faces[:,1]]-rest[faces[:,0]],rest[faces[:,2]]-rest[faces[:,0]]),axis=1).sum()/2)
        if volume0 is None:volume0=volume;area0=area
        if not np.isclose(volume,volume0,rtol=1e-12,atol=0) or not np.isclose(area,area0,rtol=1e-12,atol=0):raise RuntimeError('Balanced refinement changed the domain or pressure area')
        initial_fields=None
        if previous is not None:
            dm=np.stack([previous.original_rest[previous.corners[:,i]]-previous.original_rest[previous.corners[:,0]] for i in (1,2,3)],axis=2)
            initial_fields=interpolate(b.rest,previous.original_rest,previous.corners,np.linalg.inv(dm),previous.cells,np.asarray(fields),*old_parameters).transpose(1,0,2)
        current=[];metrics=[]
        for k,pressure in enumerate(PRESSURES):
            result['active_pressure_mmhg']=pressure;save()
            initial=initial_fields[k] if initial_fields is not None else (current[-1] if current else None)
            value,record=solver.solve(pressure*MMHG_TO_PA,initial);current.append(value);metrics.append(dict(pressure_mmhg=pressure,**record))
            print(json.dumps({'balanced_level':level,'parameters':parameters,**metrics[-1]}),flush=True)
        row={'level':level,'parameters':parameters,'nodes':len(b.rest),'elements':len(tets),'volume_m3':volume,'pressure_area_m2':area,'pressure_cases':metrics}
        if previous is not None:
            e14=comparison(previous,fields,old_parameters,b,current,tetra_rule())
            e64=comparison(previous,fields,old_parameters,b,current,comparison_rule())
            difference=np.abs(e14-e64);conservative=e64+difference;maximum=float(conservative.max())
            row.update(volume_L2_change_14point=e14.tolist(),volume_L2_change_64point=e64.tolist(),quadrature_difference=difference.tolist(),
                conservative_maximum_change=maximum,change_decreased=last is None or maximum<last)
            result['passed']=bool(level>=2 and maximum<=.01 and difference.max()<=.0001 and row['change_decreased']);last=maximum
        result['cases'].append(row)
        np.savez_compressed(NEW/f'tube_balanced_P2_level{level}.npz',corner_rest=rest,corner_tets=tets,corner_faces=faces,corner_fixed=fixed,
            rest=b.rest,cells=b.cells,faces=b.faces,fixed=b.fixed,pressures=np.array(PRESSURES),displacements=np.asarray(current),implementation_sha256=code)
        save();previous=b;fields=current;old_parameters=parameters
        del solver,initial_fields;gc.collect()
        for name in ('fs','ss','jac','u','g','out','external','buffer','linear_cells','linear_faces'):
            if hasattr(previous,name):delattr(previous,name)
        if result['passed']:break
    if digest()!=code:raise RuntimeError('Balanced reference implementation changed while running')
    result.update(state='complete' if result['passed'] else 'refinement_limit',ROM_publication_permitted=result['passed']);save();return result


if __name__=='__main__':
    result=run();print(json.dumps({'balanced_tube_passed':result['passed']}),flush=True)
