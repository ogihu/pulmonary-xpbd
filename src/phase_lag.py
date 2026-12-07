"""Direct phase-lag computation for patient 52 (T15) from the stored 240-Hz FEM trajectory and the validated ROM.

Signals: projection of the free-node displacement on the reduced static 10-mmHg shape, and the Euclidean free-node
displacement norm. For each pair the time shift tau that best aligns a(t) with b(t - tau) is found on the rising
(0.1-0.3 s) and falling (0.55-0.75 s) ramps; tau > 0 means a lags b. An amplitude difference also appears as an apparent
lag on a ramp, so tau is reported raw and after scaling b by the plateau amplitude ratio (0.35-0.55 s).
The quasi-static reference is the reduced static solution at the same pressure (FEM static solutions per step are not stored).
The stored 960-Hz FEM trajectory at the same 240 times separates the time-discretization part of the 240-Hz lag.

  python -m src.phase_lag
"""
import json,time
import numpy as np
from .p2_spatial_campaign import NEW
from .nonlinear_reduced import step
from .p2_candidate_run import static_coordinates
from .patient_reduced import pressure_protocol
from .file_hash import sha256_file as sha

PATIENT,DT,RATE,STEPS=52,1/240,5.,240
WINDOWS={'rising':(.1,.3),'falling':(.55,.75)};PLATEAU=(.35,.55)


def lag(a,b,times,window,scale=1.):
    """Least-squares shift of b onto a inside the window, plus the first-order estimate; seconds."""
    grid=np.r_[0.,times];b_full=np.r_[0.,b]*scale
    inside=(times>window[0]+DT)&(times<window[1]-DT)
    shifts=np.linspace(-2*DT,2*DT,4001)
    cost=np.array([float(np.sum((a[inside]-np.interp(times[inside]-s,grid,b_full))**2)) for s in shifts])
    k=int(np.clip(np.argmin(cost),1,len(shifts)-2));h=shifts[1]-shifts[0];c=cost[k-1:k+2];curvature=c[0]-2*c[1]+c[2]
    best=float(shifts[k]+(h*(c[0]-c[2])/(2*curvature) if curvature>0 else 0.))
    slope=np.gradient(b*scale,times)[inside]
    first_order=float(-np.sum((a[inside]-b[inside]*scale)*slope)/max(np.sum(slope**2),1e-300))
    return {'least_squares_s':best,'first_order_s':first_order,'least_squares_fraction_of_dt':best/DT,'steps_used':int(inside.sum()),
        'at_search_bound':bool(abs(best)>=2*DT*.999)}


def pair(a,b,times):
    plateau=(times>=PLATEAU[0])&(times<PLATEAU[1]);ratio=float(np.mean(a[plateau])/np.mean(b[plateau]))
    return {'plateau_amplitude_ratio_a_over_b':ratio,
        **{name:{'raw':lag(a,b,times,w),'amplitude_corrected':lag(a,b,times,w,ratio)} for name,w in WINDOWS.items()}}


def run():
    started=time.perf_counter();tag=f'patient{PATIENT}'
    candidate=json.loads((NEW/f'{tag}_P2_candidate_validation.json').read_text(encoding='utf-8'))
    model_path=NEW/f'{tag}_P2_reduced_candidate.npz';trace_path=NEW/f'{tag}_P2_time_240.npy'
    level=NEW/f"{tag}_P2_level{candidate['spatial_reference_level']}.npz"
    temporal=json.loads((NEW/f'{tag}_P2_time_convergence.json').read_text(encoding='utf-8'))
    if sha(model_path)!=candidate['model_sha256']:raise RuntimeError('Model differs from the validated candidate')
    with np.load(level) as data:free=np.flatnonzero(np.repeat(~data['fixed'],3))
    with np.load(model_path) as data:phi=data['shapes'][free];model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    rank=phi.shape[1];times=np.arange(1,STEPS+1)*DT;scales=np.array([pressure_protocol(t,'filtered_release') for t in times])
    q=np.zeros(rank);v=q.copy();dynamic=[]
    for s in scales:q,v,_=step(q,v,s,model,DT,RATE);dynamic.append(q.copy())
    dynamic=np.array(dynamic);static=[];guess=np.zeros(rank)
    for s in scales:
        guess=static_coordinates(model,s,guess) if s>0 else np.zeros(rank);static.append(guess.copy())
    static=np.array(static)
    shape=phi@static_coordinates(model,1.,static[np.argmax(scales)]);direction=shape/np.linalg.norm(shape)
    weights=phi.T@direction;gram=phi.T@phi;del phi,shape
    def signals(coordinates):
        return {'projection_on_static_10mmHg_shape_m':coordinates@weights,'free_node_norm_m':np.sqrt(np.einsum('ti,ij,tj->t',coordinates,gram,coordinates))}
    rom_dynamic,rom_static=signals(dynamic),signals(static)
    def fem_signals(path):
        trace=np.load(path,mmap_mode='r');out={'projection_on_static_10mmHg_shape_m':np.zeros(STEPS),'free_node_norm_m':np.zeros(STEPS)}
        if trace.shape!=(STEPS,len(free)):raise RuntimeError(f'{path.name} is not sampled at the 240 common times')
        for i in range(STEPS):
            row=np.asarray(trace[i]);out['projection_on_static_10mmHg_shape_m'][i]=row@direction;out['free_node_norm_m'][i]=np.linalg.norm(row)
        return out
    fem=fem_signals(trace_path);fem960=fem_signals(NEW/f'{tag}_P2_time_960.npy')
    results={}
    for name in fem:
        results[name]={'ROM_vs_FEM':pair(rom_dynamic[name],fem[name],times),
            'FEM_dynamic_vs_quasi_static':pair(fem[name],rom_static[name],times),
            'ROM_dynamic_vs_ROM_static':pair(rom_dynamic[name],rom_static[name],times),
            'FEM960_vs_quasi_static':pair(fem960[name],rom_static[name],times),
            'FEM240_vs_FEM960':pair(fem[name],fem960[name],times),
            'ROM_vs_FEM960':pair(rom_dynamic[name],fem960[name],times)}
    result={'patient_id':PATIENT,'task':'T15 direct phase lag','protocol':'10-mmHg increment, filtered_release, 240 Hz, one cycle from rest',
        'model_sha256':candidate['model_sha256'],'FEM_trace':trace_path.name,'FEM_trace_rate_hz':240,
        'FEM_time_record_signature':temporal.get('signature'),'damping_rate_per_second':RATE,'damping_is_assumed':True,
        'sign_convention':'tau > 0: the first signal lags the second (a(t) ~ b(t - tau))',
        'search_range_s':[-2*DT,2*DT],'search_grid_step_s':4*DT/4000,'sample_interval_s':DT,
        'interpretation':('lags are interpolation-based estimates from signals sampled every 4.17 ms (least-squares shift with parabolic refinement); '
            'the search grid step is not a measurement resolution, and microsecond values are not established physical delays. '
            'They only bound the lag as a small fraction of one sample on this input; quasi-static behaviour needs separate inertia/response evidence.'),
        'quasi_static_reference':'reduced static solution at the same pressure; a proxy for the FEM static solution, whose held-out static ROM error is recorded in the candidate record',
        'amplitude_note':'on a ramp an amplitude mismatch is indistinguishable from a shift to first order; the amplitude-corrected value removes the plateau ratio',
        'results':results,
        'signals':{'time_s':times.tolist(),'pressure_scale':scales.tolist(),
            'FEM':{k:v.tolist() for k,v in fem.items()},'FEM960_at_common_times':{k:v.tolist() for k,v in fem960.items()},'ROM_dynamic':{k:v.tolist() for k,v in rom_dynamic.items()},
            'ROM_static':{k:v.tolist() for k,v in rom_static.items()}},
        'scope':'one input (0.2-s ramps, 0-10 mmHg); lags below the solver tolerance are not resolved; not a frequency-domain phase',
        'wall_seconds':time.perf_counter()-started}
    (NEW/f'{tag}_P2_phase_lag.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result


def main():
    result=run()
    for signal,rows in result['results'].items():
        for name,row in rows.items():
            print(signal[:10],name,'ratio',f"{row['plateau_amplitude_ratio_a_over_b']:.8f}",
                {w:'raw %.3f / corrected %.3f / first-order %.3f us%s'%(row[w]['raw']['least_squares_s']*1e6,row[w]['amplitude_corrected']['least_squares_s']*1e6,
                    row[w]['raw']['first_order_s']*1e6,' (bound)' if row[w]['raw']['at_search_bound'] else '') for w in WINDOWS})
    print('wall',round(result['wall_seconds'],1),'s')


if __name__=='__main__':main()
