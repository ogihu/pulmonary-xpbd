import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def test_all_source_files_match_repository_checksums():
    path=ROOT/'01_원본데이터'/'06_추가공개자료'/'KU_Leuven_ALMEEP_v4_1'/'download_manifest.json'
    manifest=json.loads(path.read_text(encoding='utf-8-sig'))
    assert len(manifest['files'])==19
    for entry in manifest['files']:
        contents=Path(entry['path']).read_bytes()
        assert hashlib.md5(contents).hexdigest()==entry['md5']


def test_PAP_is_calibrated_and_has_provenance():
    path=ROOT/'PulseOrganSim'/'Assets'/'Models'/'MeasuredPAP.json'
    data=json.loads(path.read_text(encoding='utf-8'))
    t=np.array(data['time_seconds']);p=np.array(data['pressure_mmhg'])
    assert data['units']=='mmHg'
    assert len(t)==len(p) and np.all(np.diff(t)>0)
    assert np.isfinite(p).all() and 0<p.min()<p.max()<120
    assert not data['patient_matched_to_PULSE'] and not data['amplitude_rescaled']
    assert data['source_doi']=='10.13026/C26K5Q'
