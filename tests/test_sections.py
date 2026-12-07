import numpy as np
from src.section_metrics import plane_area
from src.section_metrics import mesh_plane_areas
from types import SimpleNamespace


def prism(poly):
    n=len(poly); p=np.array([[x,y,z] for z in (-1,1) for x,y in poly],float)
    f=[]
    for i in range(n):
        j=(i+1)%n; f.extend([[i,j,n+j],[i,n+j,n+i]])
    return p,np.array(f)


def test_concave_section_not_convex_hull():
    p,f=prism([(0,0),(2,0),(2,1),(1,1),(1,2),(0,2)])
    assert np.isclose(plane_area(p,f,[0,0,0],[0,0,1]),3.)


def test_open_section_rejected():
    p,f=prism([(0,0),(2,0),(2,1),(0,1)])
    assert not np.isfinite(plane_area(p,f[:-2],[0,0,0],[0,0,1]))


def test_reference_cut_uses_geometry_and_keeps_same_plane_for_both_fields():
    p,f=prism([(0,0),(2,0),(2,1),(1,1),(1,2),(0,2)])
    mesh=SimpleNamespace(rest_points_m=p,pressure_triangles=f,inner_mask=np.ones(len(p),dtype=bool),
        end_centres_m=np.array([[.2,0,1],[-.2,0,1],[0,0,-1]]))
    report=mesh_plane_areas(mesh,p*[1.1,1,1],p*[1.2,1,1])
    assert report['section_status']=='closed_contours'
    assert report['section_plane_selection']=='RVOT_to_branch_midpoint_reference_only'
    assert np.isclose(report['fem_section_area_mm2'],3.6e6)
    assert np.isclose(report['xpbd_section_area_mm2'],3.3e6)
    assert not report['section_plane_selected_using_prediction_error']
    assert not report['section_matches_clinical_CMR_plane']
