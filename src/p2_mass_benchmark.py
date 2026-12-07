"""Interleaved mass-operator microbenchmark, never a full-FEM speedup claim."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from .p2_fem import QuadraticStVK
from .p2_dynamic import CachedConsistentMass
from .balanced_tube_mesh import mesh
from .p2_spatial_campaign import NEW


def main():
    b=QuadraticStVK(*mesh(8,2,24));fast=CachedConsistentMass(b)
    value=np.random.default_rng(241).normal(size=b.rest.shape)
    exact=b.mass_action(value);candidate=fast(value)
    error=float(np.linalg.norm(candidate-exact)/np.linalg.norm(exact))
    if error>1e-12:raise RuntimeError('Cached mass operator differs from quadrature')
    samples=[[],[]]
    for repeat in range(9):
        for kind in ((0,1) if repeat%2==0 else (1,0)):
            started=time.perf_counter();(b.mass_action if kind==0 else fast)(value)
            samples[kind].append(time.perf_counter()-started)
    original,optimized=(float(np.median(v)) for v in samples)
    result={'state':'complete','passed':True,'elements':len(b.cells),'nodes':len(b.rest),
            'relative_operator_L2_difference':error,'original_seconds':samples[0],
            'cached_seconds':samples[1],'median_original_seconds':original,
            'median_cached_seconds':optimized,'median_mass_operator_ratio':original/optimized,
            'timing_condition':'concurrent_patient_spatial_reference; interleaved_same_process_FP64_CPU',
            'compilation_and_warmup_excluded':True,'full_FEM_speedup_claimed':False,
            'Unity_speedup_claimed':False,'dynamic_source_sha256':hashlib.sha256(
                Path(__file__).with_name('p2_dynamic.py').read_bytes()).hexdigest()}
    NEW.mkdir(exist_ok=True);(NEW/'cached_consistent_mass_benchmark.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
