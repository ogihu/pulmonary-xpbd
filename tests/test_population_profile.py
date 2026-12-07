import numpy as np
from src.population_profile import surface_features,fixed_split,select_medoid


def test_area_moments_are_independent_of_triangle_refinement_and_translation():
    p=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
    t=np.array([[0,1,2],[0,3,1],[0,2,3],[1,3,2]])
    refined=p.tolist();tri=[]
    for a,b,c in t:
        centre=(p[a]+p[b]+p[c])/3;k=len(refined);refined.append(centre)
        tri.extend([[a,b,k],[b,c,k],[c,a,k]])
    one=surface_features(p,t);two=surface_features(np.array(refined)+[5,10,20],np.array(tri))
    assert np.isclose(one['surface_area_mm2'],two['surface_area_mm2'])
    assert np.allclose(one['principal_rms_mm'],two['principal_rms_mm'])


def test_holdout_is_fixed_disjoint_and_medoid_is_an_existing_case():
    ids=list(range(1,61));groups=['adult']*20+['pediatric']*40
    a,b=fixed_split(ids,groups)
    assert len(a)==40 and len(b)==20 and not set(a)&set(b)
    assert (a,b)==fixed_split(ids,groups)
    assert select_medoid(np.array([[0.],[1.],[10.]]),[1,2,3])==2
