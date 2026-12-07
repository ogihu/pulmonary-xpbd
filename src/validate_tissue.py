"""Fit on three animals and evaluate the held-out fourth (A/B stay together)."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares
from .tissue_material import nominal_stress


def main():
    root=Path(__file__).resolve().parents[2]
    folder=root/'01_원본데이터'/'06_추가공개자료'/'KU_Leuven_ALMEEP_v4_1'
    samples=[]
    for path in sorted((folder/'data').glob('*.csv')):
        data=np.genfromtxt(path,delimiter=',',names=True)
        x=np.c_[data['F11'],data['F22']]
        y=np.c_[data['P11'],data['P22']]*1e6
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(x<=0):
            raise ValueError(f'Invalid sample {path.name}')
        samples.append({'id':path.stem,'animal':path.stem.split('_')[-3], 'x':x,'y':y})
    animals=sorted({s['animal'] for s in samples})
    if len(animals)!=4: raise ValueError(f'Expected four source animals, found {animals}')
    folds=[]
    for animal in animals:
        train=[s for s in samples if s['animal']!=animal]
        test=[s for s in samples if s['animal']==animal]
        x=np.concatenate([s['x'] for s in train]); y=np.concatenate([s['y'] for s in train])
        scale=np.maximum(np.sqrt(np.mean(y*y,axis=0)),1.)
        def unpack(z):return [np.exp(z[0]),np.exp(z[1]),np.exp(z[2]),z[3]]
        def fun(z):return ((nominal_stress(x,unpack(z))-y)/scale).ravel()
        best=None
        for angle in (.3,.8,1.2):
            fit=least_squares(fun,[np.log(1000),np.log(1000),np.log(.5),angle],
                bounds=([np.log(.01),np.log(.01),np.log(.001),.01],
                        [np.log(1e7),np.log(1e7),np.log(100),1.56]),max_nfev=600)
            if best is None or fit.cost<best.cost:best=fit
        parameters=unpack(best.x); held=[]
        for s in test:
            prediction=nominal_stress(s['x'],parameters)
            nrmse=float(np.linalg.norm(prediction-s['y'])/np.linalg.norm(s['y']))
            held.append({'sample_id':s['id'],'relative_stress_rmse':nrmse,
                'axial_rmse_pa':float(np.sqrt(np.mean((prediction[:,0]-s['y'][:,0])**2))),
                'circumferential_rmse_pa':float(np.sqrt(np.mean((prediction[:,1]-s['y'][:,1])**2))),
                'points':len(s['x'])})
        folds.append({'held_out_animal':animal,'training_samples':[s['id'] for s in train],
            'parameters_c_pa_k1_pa_k2_theta_rad':parameters,'optimization_success':bool(best.success),
            'held_out_samples':held})
        print(animal,held,flush=True)
    result={'source_doi':'10.48804/ALMEEP','species':'ovine','source_animals':4,'samples':8,
        'unit_conversion':'CSV stress * 1000 = kPa in original plotting code; CSV * 1e6 = Pa',
        'unit_evidence':'code/CANN4Artery_main_loop.py lines 112,115 and PlotArtery_p.py kPa axes',
        'strain_measure':'stretch, not Green strain','stress_measure':'nominal first Piola stress',
        'model':'incompressible plane-stress HGO, two symmetric fiber families',
        'validation':'leave-one-animal-out; no A/B leakage across folds',
        'fits_are_patient_specific':False,'xpbd_finite_strain_integration_validated':False,
        'folds':folds,'median_held_out_relative_stress_rmse':float(np.median([
            s['relative_stress_rmse'] for f in folds for s in f['held_out_samples']]))}
    out=root/'03_분석결과'/'09_verified_upgrade';out.mkdir(parents=True,exist_ok=True)
    (out/'tissue_leave_one_animal_out.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
