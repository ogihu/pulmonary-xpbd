"""Archive converged checkpoint states for explicit sampled ROM comparisons."""
from pathlib import Path
import argparse,time,json,zipfile
import numpy as np
from .project import OUT
from .nonlinear_reduced import physics_recipe_digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--patients',default='42,52');p.add_argument('--max-seconds',type=float,default=14400);a=p.parse_args()
    ids=list(map(int,a.patients.split(',')));deadline=time.monotonic()+a.max_seconds;recipe=physics_recipe_digest();done=set();seen={}
    while len(done)<len(ids) and time.monotonic()<deadline:
        if physics_recipe_digest()!=recipe:raise RuntimeError('Reference physics changed during capture')
        for pid in ids:
            path=OUT/f'patient_{pid:02d}_nonlinear_transient_checkpoint.npz'
            if not path.exists() or pid in done:continue
            try:
                with np.load(path) as checkpoint:
                    index=int(checkpoint['index'])
                    if seen.get(pid)==index:continue
                    destination=OUT/f'patient_{pid:02d}_full_FEM_sample_{index:04d}.npz'
                    np.savez_compressed(destination,index=index,u=checkpoint['u'],reference_signature=checkpoint['signature'],physics_recipe_sha256=recipe)
                    seen[pid]=index;print(json.dumps({'patient_id':pid,'saved_sample_step':index}),flush=True)
                    if index>=240:done.add(pid)
            except (OSError,ValueError,EOFError,zipfile.BadZipFile):continue  # writer may be replacing a compressed checkpoint
        time.sleep(2)
    (OUT/'FEM_sample_capture.json').write_text(json.dumps({'captured_through':seen,'completed_ids':sorted(done),
        'whole_trajectory_saved':False,'physics_recipe_sha256':recipe,'timed_out':len(done)<len(ids)},indent=2),encoding='utf-8')


if __name__=='__main__':main()
