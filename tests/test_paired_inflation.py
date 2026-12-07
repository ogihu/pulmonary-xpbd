import numpy as np
from src.paired_inflation import pressure_goh,read_inputs,SOURCE


def test_undeformed_zero_stress_and_neo_hookean_pressure_convergence():
    radius=np.linspace(1.,1.2,1000)
    params=[.02,0,1,0,0]
    assert abs(pressure_goh(1.,radius,np.ones_like(radius),1.,1.,params))<1e-14
    p=pressure_goh(1.1,radius,np.ones_like(radius),1.,1.,params)
    assert p>0
    # Exact incompressible neo-Hookean thick tube pressure at unit axial stretch.
    a=1.1;b=np.sqrt(a*a+1.2**2-1)
    exact=.02*(np.log((1.2*a/b)**2)+(a*a-1)*(1/(a*a)-1/(b*b)))
    assert np.isclose(p,exact,rtol=1e-6)


def test_official_sample_ids_and_units_are_not_offset():
    rows=read_inputs(SOURCE/'extracted'/'extension-inflation'/'extension-inflation'/'PB_ALL_DATA.xlsx')
    assert rows['A']['sample_id']=='2503240005'
    assert rows['B']['sample_id']=='2603240005'
    assert rows['E']['sample_id']=='2703240010'
    assert rows['B']['source_workbook_row']==5
