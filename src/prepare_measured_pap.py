"""Download a bounded measured PAP segment with provenance, without amplitude rescaling."""
from pathlib import Path
import hashlib
import json
import numpy as np
import wfdb


def main():
    root=Path(__file__).resolve().parents[2]
    out=root/'01_원본데이터'/'06_추가공개자료'/'MGH_PAP_segment'
    out.mkdir(parents=True,exist_ok=True)
    selected=None
    for record in ('mgh035','mgh001','mgh002','mgh003'):
        header=wfdb.rdheader(record,pn_dir='mghdb/1.0.0')
        channel=next((i for i,s in enumerate(header.sig_name) if s.upper()=='PAP'),None)
        if channel is None: continue
        # A PAP label alone does not establish a pressure calibration.
        if header.units[channel].lower() != 'mmhg':
            print(f'Skipping {record}: PAP header unit is {header.units[channel]}',flush=True)
            continue
        for start in (600,900,1200,1500,1800):
            rec=wfdb.rdrecord(record,pn_dir='mghdb/1.0.0',sampfrom=int(start*header.fs),
                sampto=int((start+10)*header.fs),channels=[channel])
            pressure=rec.p_signal[:,0]
            # Basic machine QC only, not a clinician's artifact review.
            if not np.isfinite(pressure).all(): continue
            lo,hi=np.percentile(pressure,[1,99])
            if lo < 3 or hi > 120 or hi-lo < 2 or np.min(pressure) < 0: continue
            selected=(record,header,channel,start,pressure); break
        if selected: break
    if selected is None: raise RuntimeError('No candidate passed basic PAP quality checks')
    record,header,channel,start,p=selected
    t=np.arange(len(p))/header.fs
    np.save(out/'measured_samples_mmhg.npy',p)
    np.savetxt(out/'measured_pap.csv',np.c_[t,p],delimiter=',',header='time_s,pressure_mmhg',comments='')
    # Resampling changes sampling rate only; preserves physical pressure values.
    times=np.arange(0,t[-1],.005)
    samples=np.interp(times,t,p)
    payload={'record_id':record,'source_doi':'10.13026/C26K5Q',
        'source_url':'https://physionet.org/content/mghdb/1.0.0/',
        'license':'Open Data Commons Attribution License v1.0',
        'source_start_seconds':start,'source_sampling_hz':float(header.fs),
        'channel':header.sig_name[channel],'units':header.units[channel],
        'source_comments':header.comments,'time_seconds':times.tolist(),'pressure_mmhg':samples.tolist(),
        'duration_seconds':float(times[-1]),'patient_matched_to_PULSE':False,
        'amplitude_rescaled':False,'clinical_artifact_review_completed':False,
        'minimum_mmhg':float(p.min()),'maximum_mmhg':float(p.max()),'mean_mmhg':float(p.mean()),
        'raw_samples_sha256':hashlib.sha256((out/'measured_samples_mmhg.npy').read_bytes()).hexdigest()}
    (out/'MeasuredPAP.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    unity=root/'PulseOrganSim'/'Assets'/'Models'/'MeasuredPAP.json'
    unity.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in payload.items() if k not in ('time_seconds','pressure_mmhg','source_comments')},indent=2))


if __name__=='__main__': main()
