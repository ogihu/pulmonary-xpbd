"""Paired ovine carotid inflation benchmark, not pulmonary-patient validation.

Read-only extraction of KU Leuven source workbook/MAT measurements. Independent
GOH thick-wall pressure integral, following the repository's residual-stretch
mapping. Planar-biaxial fitted parameters are NOT refitted to inflation data.
"""
from pathlib import Path
import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from scipy.io import loadmat
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'01_원본데이터'/'06_추가공개자료'/'KU_Leuven_3SI2PR'
MMHG_TO_MPA=0.000133322384


def read_inputs(path):
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        strings=[''.join(n.itertext()) for n in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns)]
        sheet=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    records={}
    for row in sheet.findall('m:sheetData/m:row',ns):
        number=int(row.get('r'))
        if number not in range(4,9):continue
        cells={}
        for c in row.findall('m:c',ns):
            v=c.find('m:v',ns)
            if v is None:continue
            cells[c.get('r').rstrip('0123456789')]=strings[int(v.text)] if c.get('t')=='s' else float(v.text)
        sample=cells['A']
        def identifier(v):return str(int(v)) if isinstance(v,(float,int)) else str(v)
        records[sample]={'sample_id':identifier(cells['B']),'ring_id':identifier(cells['L']),
            'parameters_MPa_dimensionless_rad':[cells[c] for c in ('G','H','I','J','K')],
            'open_inner_diameter_mm':cells['N'],'open_outer_diameter_mm':cells['O'],
            'opening_angle_degrees':cells['P'],'closed_inner_diameter_mm':cells['Q'],
            'closed_outer_diameter_mm':cells['R'],'source_workbook_row':number,
            'axial_stretch':1.75,'axial_stretch_source':'Displ75_LC5 / perform_WSE.py lam_z = 1.75'}
    if set(records)!=set('ABCDE'):raise ValueError('Sample map incomplete')
    return records


def pressure_goh(inner_radius,closed_radii,gtheta,gz,axial,parameters):
    c,k1,k2,kappa,alpha=parameters
    radii=np.sqrt(inner_radius**2+(closed_radii**2-closed_radii[0]**2)/axial)
    lt=radii/closed_radii*gtheta;lz=axial*gz;lr=1/(lt*lz)
    invariant=lr**2+lt**2+lz**2
    e=np.maximum(kappa*invariant+(1-3*kappa)*(lt**2*np.cos(alpha)**2+lz**2*np.sin(alpha)**2)-1,0)
    exponent=k2*e**2
    if np.any(exponent>80):raise FloatingPointError('Outside stable constitutive range')
    difference=2*c*(lt**2-lr**2)+4*k1*e*np.exp(exponent)*(kappa*(lt**2-lr**2)+(1-3*kappa)*lt**2*np.cos(alpha)**2)
    return float(np.trapezoid(difference/radii,radii))


def curve(record,pressures,nip=160):
    closed=np.linspace(record['closed_inner_diameter_mm']/2,record['closed_outer_diameter_mm']/2,nip)
    opened=np.linspace(record['open_inner_diameter_mm']/2,record['open_outer_diameter_mm']/2,nip)
    angle=np.deg2rad(record['opening_angle_degrees'])
    gtheta=2*np.pi*closed/((2*np.pi-angle)*opened)
    pars=record['parameters_MPa_dimensionless_rad'];axial=record['axial_stretch']
    # Equilibrium of measured closed ring at zero pressure and unit axial stretch.
    gz=brentq(lambda g:pressure_goh(closed[0],closed,gtheta,g,1,pars),.25,4,xtol=1e-12)
    diameters=[];residuals=[]
    candidates=[]
    for radius in np.geomspace(.5*closed[0],3*closed[0],160):
        try:candidates.append((radius,pressure_goh(radius,closed,gtheta,gz,axial,pars)))
        except FloatingPointError:continue
    for pressure in pressures:
        target=pressure*MMHG_TO_MPA
        def balance(r):return pressure_goh(r,closed,gtheta,gz,axial,pars)-target
        brackets=[(a[0],b[0]) for a,b in zip(candidates[:-1],candidates[1:]) if a[1]<=target<=b[1]]
        if len(brackets)!=1:raise ValueError('No unique positive-stiffness equilibrium branch')
        low,high=brackets[0]
        ri=brentq(balance,low,high,xtol=1e-11)
        ro=np.sqrt(ri**2+(closed[-1]**2-closed[0]**2)/axial)
        diameters.append(2*ro);residuals.append(abs(balance(ri))/MMHG_TO_MPA)
    return np.array(diameters),gz,max(residuals,default=0)


def main():
    base=SOURCE/'extracted'/'extension-inflation'/'extension-inflation'
    inputs=read_inputs(base/'PB_ALL_DATA.xlsx');records=[];unity=[]
    for sample,record in inputs.items():
        p_path=base/sample/'EI_LoadStepData.mat';d_path=base/sample/'LoadSteps_rowWidths.mat'
        pressure=loadmat(p_path)['Displ75_LC5_Infl_pressure'].ravel()
        widths=loadmat(d_path)['Displ75_LC5_Infl_RowWidths']
        if widths.shape[1]!=pressure.size:raise ValueError('Unpaired pressure and diameter lengths')
        # Same row as the authors' forward-model script. Preserve, never shift, sensor baseline.
        diameter=widths[5];valid=np.isfinite(pressure)&np.isfinite(diameter)&(pressure>0)&(diameter>0)
        p=pressure[valid];d=diameter[valid]
        predicted,gz,force_error=curve(record,p)
        predicted_fine,_,_=curve(record,np.array([p.min(),p.max()]),320)
        predicted_coarse,_,_=curve(record,np.array([p.min(),p.max()]),80)
        r={**record,'sample':sample,'points':int(valid.sum()),'excluded_nonpositive_or_nonfinite':int((~valid).sum()),
            'pressure_range_mmhg':[float(p.min()),float(p.max())],
            'absolute_diameter_relative_rmse':float(np.linalg.norm(predicted-d)/np.linalg.norm(d)),
            'relative_inflation_curve_rmse':float(np.linalg.norm(predicted/predicted[0]-d/d[0])/np.sqrt(len(d))),
            'closed_ring_axial_residual_stretch':gz,'max_equilibrium_residual_mmhg':force_error,
            'quadrature_80_vs_320_relative_error':float(np.linalg.norm(predicted_fine-predicted_coarse)/np.linalg.norm(predicted_fine)),
            'inflation_data_used_to_fit_material':False,
            'sha256_pressure':hashlib.sha256(p_path.read_bytes()).hexdigest(),
            'sha256_diameter':hashlib.sha256(d_path.read_bytes()).hexdigest()}
        records.append(r)
        unity.append({'sample':sample,'pressure_mmhg':p.tolist(),'measured_outer_diameter_mm':d.tolist(),
            'predicted_outer_diameter_mm':predicted.tolist(),'axial_stretch':1.75,
            'absolute_relative_rmse':r['absolute_diameter_relative_rmse']})
        print(json.dumps({k:r[k] for k in ('sample','points','absolute_diameter_relative_rmse','relative_inflation_curve_rmse','max_equilibrium_residual_mmhg')}),flush=True)
        np.savetxt(SOURCE/f'paired_inflation_{sample}.csv',np.column_stack([p,d,predicted]),delimiter=',',
            header='pressure_mmhg,measured_outer_diameter_mm,GOH_predicted_outer_diameter_mm',comments='')
    out=ROOT/'03_분석결과'/'09_verified_upgrade'
    result={'doi':'10.48804/3SI2PR','species':'ovine','vessel':'carotid','license':'MIT',
        'scope':'same_artery_cross_loading_material_prediction_not_PULSE_validation',
        'pressure_baseline_shifted':False,'parameters_fitted_to_inflation':False,
        'median_absolute_diameter_relative_rmse':float(np.median([r['absolute_diameter_relative_rmse'] for r in records])),
        'cases':records,'numerical_equilibrium_passed':all(r['max_equilibrium_residual_mmhg']<1e-4 for r in records),
        'biological_accuracy_pass_claimed':False}
    (out/'paired_inflation_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    exported={'doi':result['doi'],'species':'ovine','vessel':'carotid','not_patient_matched':True,
        'not_XPBD_result':True,'cases':unity}
    (ROOT/'PulseOrganSim'/'Assets'/'Models'/'PairedInflation.json').write_text(json.dumps(exported),encoding='utf-8')


if __name__=='__main__':main()
