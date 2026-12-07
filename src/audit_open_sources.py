"""Source provenance and capability audit; no extrapolation between organs/species."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'01_원본데이터'/'06_추가공개자료'


def verify_manifest(folder):
    data=json.loads((folder/'download_manifest.json').read_text(encoding='utf-8'))
    for item in data['files']:
        blob=(folder/item['filename']).read_bytes()
        if hashlib.md5(blob).hexdigest()!=item['md5']:raise ValueError('Modified downloaded file: '+item['filename'])
        if hashlib.sha256(blob).hexdigest()!=item['sha256']:raise ValueError('SHA256 mismatch')
    return len(data['files'])


def main():
    counts={name:verify_manifest(BASE/name) for name in ('KU_Leuven_3SI2PR','KU_Leuven_LGZZE4','RoyalSociety_Postnatal_32088095')}
    ring=[]
    for path in sorted((BASE/'KU_Leuven_LGZZE4'/'extracted').rglob('PA_Ross*.csv')):
        if path.name.startswith('._'):continue
        data=np.genfromtxt(path,delimiter=',',names=True)
        if data.dtype.names!=('Fz','disp'):raise ValueError('Unexpected ring data columns')
        if not np.isfinite(data['Fz']).all() or not np.isfinite(data['disp']).all():raise ValueError('Invalid ring measurements')
        ring.append({'sample':path.stem,'points':len(data),'force_N_range':[float(data['Fz'].min()),float(data['Fz'].max())],
            'displacement_mm_range':[float(data['disp'].min()),float(data['disp'].max())],
            'force_tare_modified':False,'force_converted_to_tissue_modulus':False,
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    if len(ring)!=6:raise ValueError('Expected six separate native PA ring files')
    records=[
        {'id':'ALMEEP','doi':'10.48804/ALMEEP','organ':'pulmonary artery','species':'ovine',
            'use':'biaxial tissue stress-stretch validation','human_patient_matched':False},
        {'id':'3SI2PR','doi':'10.48804/3SI2PR','organ':'carotid artery','species':'ovine','license':'MIT',
            'use':'paired geometry/material/inflation cross-loading validation','pulmonary_validation':False},
        {'id':'LGZZE4','doi':'10.48804/LGZZE4','organ':'pulmonary autograft and support','license':'MIT',
            'species_context':'rat Ross-procedure preclinical experiment per repository readme',
            'use':'six PA ring force-displacement measurements and support modeling reference',
            'paired_pressure_diameter_time_series_acquired':False},
        {'id':'Postnatal','doi':'10.6084/m9.figshare.32088095.v1','organ':'pulmonary artery','species':'mouse','license':'CC BY 4.0',
            'use':'published simulation framework and developmental constitutive reference',
            'raw_inflation_measurements_confirmed':False},
        {'id':'Haider2024','doi':'10.1002/cnm.3798','organ':'left pulmonary artery','species':'mouse',
            'status':'raw_data_available_by_request_not_openly_downloaded','use':'methodology_reference_only'},
        {'id':'Colombo2024','doi':'10.1002/cnm.3803','organ':'includes sheep LPA and pulmonary trunk',
            'status':'research_data_not_shared','use':'viscoelastic_methodology_reference_only'},
        {'id':'UMN2024','doi':'10.1038/s43856-024-00614-8','organ':'pulmonary graft','species':'lamb',
            'repository':'https://hdl.handle.net/11299/264059','status':'official_repository_403_JS_challenge_download_not_completed',
            'use':'candidate_only_not_validation_data'}]
    result={'official_download_checksums_verified':True,'downloaded_file_counts':counts,
        'ring_force_unit_evidence':'LGZZE4/ring_extensions_data_optim.m ylabel Force [N], xlabel Displacement [mm]',
        'pulmonary_ring_cases':ring,'sources':records,
        'same_human_patient_pressure_wall_motion_material_acquired':False}
    (ROOT/'03_분석결과'/'09_verified_upgrade'/'open_source_catalog.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'checksums_verified':True,'new_native_PA_ring_samples':len(ring),'new_sources':counts},indent=2))


if __name__=='__main__':main()
