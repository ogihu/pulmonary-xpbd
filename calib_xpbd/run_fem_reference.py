"""FEM reference trajectories for frame-matched XPBD comparisons (CPU, saved states).

Implicit Euler with frame/64 (reference) and frame/32 (sensitivity) steps, 0.1 s ramp then
hold, plus the static FEM solution at the hold pressure. States are saved per frame so
XPBD runs (CPU or GPU) can be scored later without recomputing the reference.

One writer per output directory (running.lock). A finished reference is never overwritten.
Every completed frame is checkpointed (atomic replace); a rerun resumes only when the
checkpoint signature (parameters, physics contract, hashes of the FEM-relevant source files)
matches, otherwise it starts over and records why.

    python -B -m calib_xpbd.run_fem_reference --patient 9 --frames 48
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np

from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .fem_p1 import P1FEM
from .guard import OutputLock, memory_bytes, require_idle
from .mesh import load_patient, tube
from .metrics import error_decomposition
from .trajectory import fem_frames, ramp_hold

RESULT_FILES = ('fem_p1.py', 'trajectory.py', 'mesh.py', 'loads.py', 'contract.py')


def reference_path(mesh_name, young, pressure_mmhg, ramp_s, frames):
    return RESULT_ROOT / 'fem_reference' / f'{mesh_name}_E{young:g}_P{pressure_mmhg:g}_ramp{ramp_s:g}_F{frames}'


def signature(params: dict) -> str:
    files = code_digest()['files']
    payload = {'params': params, 'contract': CONTRACT.digest(), 'files': {f: files[f] for f in RESULT_FILES}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _atomic_save(path, write):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as handle:
        write(handle)
    os.replace(tmp, path)


def save_checkpoint(path, sig, u, v, states, diagnostics, worst):
    _atomic_save(path, lambda h: np.savez(h, u=u, v=v, states=np.array(states), worst=worst, signature=sig,
                                          diagnostics=json.dumps(diagnostics, default=float)))


def load_checkpoint(path, sig):
    if not path.exists():
        return None, 'none'
    data = np.load(path, allow_pickle=False)
    if str(data['signature']) != sig:
        return None, 'signature mismatch (ignored, started over)'
    return {'u': data['u'], 'v': data['v'], 'states': list(data['states']), 'worst': float(data['worst']),
            'diagnostics': json.loads(str(data['diagnostics']))}, f"resumed after frame {len(data['states'])}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patient', type=int, default=9, help='0 = test tube')
    parser.add_argument('--frames', type=int, default=48)
    parser.add_argument('--ramp-s', type=float, default=0.1)
    parser.add_argument('--young-kpa', type=float, default=206)
    parser.add_argument('--pressure-mmhg', type=float, default=10)
    args = parser.parse_args()
    require_idle()
    mesh = tube() if args.patient == 0 else load_patient(args.patient)
    base = reference_path(mesh.name, args.young_kpa, args.pressure_mmhg, args.ramp_s, args.frames)
    if (base / 'reference.json').exists() and \
            'finished_utc' in json.loads((base / 'reference.json').read_text(encoding='utf-8')):
        raise SystemExit(f'{base.name} already finished; not overwritten')
    lock = OutputLock(base, f'run_fem_reference --patient {args.patient}')
    try:
        params = {'mesh': mesh.name, 'young_kpa': args.young_kpa, 'pressure_mmhg': args.pressure_mmhg,
                  'ramp_s': args.ramp_s, 'frames': args.frames, 'frame_dt_s': CONTRACT.frame_dt_s}
        sig = signature(params)
        fem = P1FEM(mesh, args.young_kpa, 'stvk')
        pressure = CONTRACT.pressure_pa(args.pressure_mmhg)
        load = ramp_hold(pressure, args.ramp_s)
        record = {'mesh': mesh.summary(), **params, 'contract_digest': CONTRACT.digest(), 'code_digest': code_digest(),
                  'checkpoint_signature': sig, 'stale_lock_replaced': lock.stale,
                  'started_utc': datetime.now(timezone.utc).isoformat(), 'runs': {}}
        static_meta = base / 'static.json'
        if static_meta.exists() and json.loads(static_meta.read_text(encoding='utf-8')).get('signature') == sig:
            static = np.load(base / 'static.npy')
            record['static'] = json.loads(static_meta.read_text(encoding='utf-8'))['info']
            record['static_reused'] = True
        else:
            static, static_info = fem.static(pressure)
            _atomic_save(base / 'static.npy', lambda h: np.save(h, static))
            static_meta.write_text(json.dumps({'signature': sig, 'info': static_info}, default=float), encoding='utf-8')
            record['static'] = static_info
        states = {}
        for n in (64, 32):
            checkpoint = base / f'checkpoint_n{n}.npz'
            resume, note = load_checkpoint(checkpoint, sig)
            print(f'frame/{n}: checkpoint {note}', flush=True)

            def on_frame(u, v, done, diagnostics, worst, checkpoint=checkpoint):
                save_checkpoint(checkpoint, sig, u, v, done, diagnostics, worst)

            states[n], info = fem_frames(fem, load, CONTRACT.frame_dt_s, args.frames, n, static_state=static,
                                         static_pressure=pressure, resume=resume, on_frame=on_frame)
            np.save(base / f'frames_n{n}.npy', np.array(states[n]))
            info.update(memory=memory_bytes(), checkpoint=note,
                        wall_seconds_note='this process only; frames before a resume are not included')
            record['runs'][str(n)] = info
            (base / 'reference.json').write_text(json.dumps(record, indent=2, default=float), encoding='utf-8')
            print(f"frame/{n}: {info['wall_seconds']:.0f} s", flush=True)
        sensitivity = [error_decomposition(a, b, mesh, fem.mass)['relative_total']
                       for a, b in zip(states[32], states[64])]
        record['sensitivity_32_vs_64_per_frame'] = sensitivity
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (base / 'reference.json').write_text(json.dumps(record, indent=2, default=float), encoding='utf-8')
        for n in (64, 32):
            (base / f'checkpoint_n{n}.npz').unlink(missing_ok=True)
        print(f'sensitivity max {max(sensitivity):.3e}, final {sensitivity[-1]:.3e} -> {base}')
    finally:
        lock.release()


if __name__ == '__main__':
    main()
