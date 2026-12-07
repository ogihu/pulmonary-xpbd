"""Outcome-blind morphology profile: all 60 CMR surfaces, one patient one vote.

Area-integrated surface moments avoid vertex-density weighting. A medoid is an
existing representative anatomy, NOT an average mesh. Fixed stratified splits
and development-only example selection prevent selection by XPBD error.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parents[2]


def surface_features(points,triangles):
    x=np.asarray(points,dtype=float)[triangles]
    area=np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)/2
    total=area.sum()
    if total<=0:raise ValueError('Empty surface')
    summed=x.sum(axis=1)
    centre=np.sum(area[:,None]*summed/3,axis=0)/total
    second=(np.einsum('ni,nj->nij',summed,summed)+np.einsum('nki,nkj->nij',x,x))/12
    covariance=np.sum(area[:,None,None]*second,axis=0)/total-np.outer(centre,centre)
    rms=np.sqrt(np.maximum(np.linalg.eigvalsh(covariance)[::-1],0))
    if rms[-1]<=0:raise ValueError('Degenerate surface')
    return {'surface_area_mm2':float(total),'principal_rms_mm':rms.tolist(),
        'elongation_ratio':float(rms[0]/rms[2]),'intermediate_ratio':float(rms[1]/rms[2])}


def fixed_split(ids,groups,seed=20261026):
    rng=np.random.default_rng(seed);development=[];test=[]
    for group in sorted(set(groups)):
        members=np.array(sorted(pid for pid,g in zip(ids,groups) if g==group));rng.shuffle(members)
        n=int(round(len(members)/3));test.extend(members[:n].tolist());development.extend(members[n:].tolist())
    return sorted(development),sorted(test)


def select_medoid(matrix,ids):
    distances=cdist(matrix,matrix)
    return int(np.asarray(ids)[np.argmin(distances.sum(axis=1))])


def main():
    qc=ROOT/'03_분석결과'/'01_원본데이터_QC'/'data_manifest.csv'
    # Do not read XPBD errors or historical pass/fail flags into the selector.
    clinical=pd.read_csv(qc,usecols=['patient_id','group','age_in_cmr']).drop_duplicates('patient_id').set_index('patient_id')
    records=[];source_hashes={}
    for patient in range(1,61):
        path=ROOT/'01_원본데이터'/'04_CMR_표면메쉬_VTK_60명'/'REFERENCE_VTK_SHAPES'/f'Patient{patient:02d}.vtk'
        record={'patient_id':patient,'group':str(clinical.loc[patient,'group']),'age':float(clinical.loc[patient,'age_in_cmr'])}
        try:
            reader=vtk.vtkGenericDataObjectReader();reader.SetFileName(str(path));reader.Update()
            geometry=vtk.vtkGeometryFilter();geometry.SetInputData(reader.GetOutput());geometry.Update()
            triangulate=vtk.vtkTriangleFilter();triangulate.SetInputConnection(geometry.GetOutputPort());triangulate.Update()
            poly=triangulate.GetOutput();points=vtk_to_numpy(poly.GetPoints().GetData())
            offsets=vtk_to_numpy(poly.GetPolys().GetOffsetsArray())
            if not np.all(np.diff(offsets)==3):raise ValueError('Nontriangle surface')
            faces=vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1,3)
            record.update(surface_features(points,faces));record['status']='available'
            source_hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception as error:record.update(status='unavailable',reason=str(error))
        records.append(record)
    valid=[r for r in records if r['status']=='available'];ids=[r['patient_id'] for r in valid]
    development,test=fixed_split(ids,[r['group'] for r in valid])
    features=('surface_area_mm2','elongation_ratio','intermediate_ratio')
    raw=np.log(np.array([[r[k] for k in features] for r in valid]))
    fit=np.array([pid in development for pid in ids]);median=np.median(raw[fit],axis=0)
    scale=np.percentile(raw[fit],75,axis=0)-np.percentile(raw[fit],25,axis=0)
    normalized=(raw-median)/np.maximum(scale,1e-12)
    representative=select_medoid(normalized[fit],np.array(ids)[fit])
    strata={}
    for group in sorted(set(r['group'] for r in valid)):
        select=np.array([r['group']==group and r['patient_id'] in development for r in valid])
        strata[group]=select_medoid(normalized[select],np.array(ids)[select])
    summary={k:{'mean':float(np.mean([r[k] for r in valid])),
        'median':float(np.median([r[k] for r in valid])),
        'q25':float(np.percentile([r[k] for r in valid],25)),
        'q75':float(np.percentile([r[k] for r in valid],75))} for k in features}
    result={'cohort_n':60,'available_n':len(valid),'unavailable_n':60-len(valid),
        'mean_mesh_created':False,'patients_excluded_by_solver_error':[],
        'selection_features':list(features),'feature_integration':'surface_area_integral_not_vertex_average',
        'normalization_fit_on':'development_only','seed':20261026,
        'historical_all_patient_outcomes_already_examined':True,
        'test_split_status':'retrospective_frozen_evaluation_not_never_seen_external_validation',
        'development_ids':development,'held_out_test_ids':test,
        'representative_patient_id':representative,'development_stratum_medoids':strata,
        'representative_is_not_mean_anatomy':True,'population_statistics':summary,'cases':records,
        'source_sha256':source_hashes,'clinical_generalization_beyond_PULSE_ToF_claimed':False}
    out=ROOT/'03_분석결과'/'09_verified_upgrade'
    (out/'population_profile.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'PulseOrganSim'/'Assets'/'Models'/'PopulationProfile.json').write_text(
        json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','source_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
