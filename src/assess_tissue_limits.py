"""Retrospective external-specimen checks, never patient-wall validation."""
from pathlib import Path
import json
import numpy as np
from .patient_reduced import PROBLEM_3D


def stvk_plane_stress(stretches,young,poisson):
    x=np.asarray(stretches,dtype=float);e=(x*x-1)/2
    l3sq=1-2*poisson/(1-poisson)*e.sum(axis=1);valid=l3sq>0
    mu=young/(2*(1+poisson));lam=young*poisson/((1+poisson)*(1-2*poisson))
    e3=-poisson/(1-poisson)*e.sum(axis=1);trace=e.sum(axis=1)+e3
    stress=x*(2*mu*e+lam*trace[:,None]);stress[~valid]=np.nan
    return stress,valid,l3sq


def main():
    root=Path(__file__).resolve().parents[2];out=root/'03_분석결과'/'09_verified_upgrade'
    folder=root/'01_원본데이터'/'06_추가공개자료'/'KU_Leuven_ALMEEP_v4_1'/'data'
    samples=[]
    for path in sorted(folder.glob('*.csv')):
        data=np.genfromtxt(path,delimiter=',',names=True);x=np.c_[data['F11'],data['F22']];y=np.c_[data['P11'],data['P22']]*1e6
        samples.append({'id':path.stem,'animal':path.stem.split('_')[-3],'x':x,'y':y})
    if len(samples)!=8:raise ValueError('Expected 8 PA specimens')
    rows=[];folds=[]
    for sample in samples:
        predicted,valid,l3=stvk_plane_stress(sample['x'],PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
        rows.append({'sample':sample['id'],'valid_rows':int(valid.sum()),'total_rows':len(valid),
                     'plane_stress_domain_coverage':float(valid.mean()),'minimum_squared_thickness_stretch':float(l3.min()),
                     'conditional_stress_relative_rmse':float(np.linalg.norm(predicted[valid]-sample['y'][valid])/np.linalg.norm(sample['y'][valid]))})
    animals=sorted({s['animal'] for s in samples})
    for animal in animals:
        numerator=0.;denominator=0.
        for sample in samples:
            if sample['animal']==animal:continue
            unit,valid,_=stvk_plane_stress(sample['x'],1.,PROBLEM_3D.poisson)
            numerator+=float(np.sum(unit[valid]*sample['y'][valid]));denominator+=float(np.sum(unit[valid]**2))
        fitted=max(numerator/denominator,1.)
        checks=[]
        for sample in samples:
            if sample['animal']!=animal:continue
            prediction,valid,_=stvk_plane_stress(sample['x'],fitted,PROBLEM_3D.poisson)
            checks.append({'sample':sample['id'],'coverage':float(valid.mean()),
                'conditional_relative_rmse':float(np.linalg.norm(prediction[valid]-sample['y'][valid])/np.linalg.norm(sample['y'][valid]))})
        folds.append({'held_out_animal':animal,'training_fitted_E_pa':fitted,'checks':checks})
    result={'source_doi':'10.48804/ALMEEP','species':'ovine','anatomy':'main_pulmonary_artery','animals':len(animals),'samples':8,
            'stress_measure':'first_Piola_nominal_Pa','strain_measure':'stretch','model':'StVK with zero normal stress and nu=.45',
            'fixed_E_pa':PROBLEM_3D.young_pa,'fixed_material_checks':rows,'leave_one_animal_out_E_fit':folds,
            'clinical_patient_validation':False,'different_species_and_preparation_from_PULSE_modulus_prior':True,
            'invalid_rows_are_model_domain_failures_not_removed_from_coverage':True,
            'scope':'conditional_errors_and_domain_coverage; not directly comparable to full-domain HGO errors',
            'current_patient_runtime_material_replaced':False}
    (out/'external_PA_StVK_limits.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'domain_coverage_min':min(r['plane_stress_domain_coverage'] for r in rows),
                      'fixed_E_conditional_rmse_median':float(np.median([r['conditional_stress_relative_rmse'] for r in rows])),
                      'LOAO_fitted_conditional_rmse_median':float(np.median([c['conditional_relative_rmse'] for f in folds for c in f['checks']]))},indent=2))


if __name__=='__main__':main()
