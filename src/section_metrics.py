"""Fixed-plane intersection of the lumen surface; preserves concave contours."""
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk


def plane_area(points, faces, origin, normal):
    normal = np.asarray(normal, dtype=float)
    if np.linalg.norm(normal) == 0:
        raise ValueError('Plane normal is zero')
    surface = vtk.vtkPolyData()
    vertices = vtk.vtkPoints()
    vertices.SetData(numpy_to_vtk(np.asarray(points, dtype=float), deep=True))
    surface.SetPoints(vertices)
    cells = vtk.vtkCellArray()
    for face in faces:
        cells.InsertNextCell(3)
        for v in face: cells.InsertCellPoint(int(v))
    surface.SetPolys(cells)
    plane = vtk.vtkPlane()
    plane.SetOrigin(*origin); plane.SetNormal(*(normal/np.linalg.norm(normal)))
    cutter = vtk.vtkCutter(); cutter.SetCutFunction(plane); cutter.SetInputData(surface)
    cutter.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    clean = vtk.vtkCleanPolyData(); clean.SetInputConnection(cutter.GetOutputPort())
    clean.SetTolerance(1e-9)
    # Refuse open contours instead of filling an arbitrary convex hull.
    clean.Update()
    contours=clean.GetOutput(); degree=np.zeros(contours.GetNumberOfPoints(), dtype=int)
    for i in range(contours.GetNumberOfCells()):
        cell=contours.GetCell(i)
        for j in (0, cell.GetNumberOfPoints()-1): degree[cell.GetPointId(j)] += 1
    if len(degree)==0 or np.any(degree!=2):
        return float('nan')
    fill = vtk.vtkContourTriangulator(); fill.SetInputConnection(clean.GetOutputPort()); fill.Update()
    triangles=fill.GetOutput()
    if triangles.GetNumberOfCells()==0: return float('nan')
    total=0.
    for i in range(triangles.GetNumberOfCells()):
        c=triangles.GetCell(i)
        if c.GetNumberOfPoints()!=3: continue
        a,b,cpt=[np.asarray(triangles.GetPoint(c.GetPointId(j))) for j in range(3)]
        total += .5*np.linalg.norm(np.cross(b-a,cpt-a))
    return float(total)


def reference_plane(mesh):
    """Geometry-only engineering plane, NOT a registered PC-CMR plane.

Use the direction from RVOT end to branch-end midpoint. Select the first closed
reference cut from predetermined fractions; never select by prediction error.
"""
    centres=getattr(mesh,'end_centres_m',None)
    if centres is not None:
        lpa,rpa,rvot=np.asarray(centres)
        direction=(lpa+rpa)/2-rvot
        if np.linalg.norm(direction)>1e-9:
            normal=direction/np.linalg.norm(direction)
            for fraction in (.4,.25,.55):
                origin=rvot+fraction*direction
                if np.isfinite(plane_area(mesh.rest_points_m,mesh.pressure_triangles,origin,normal)):
                    return origin,normal,'RVOT_to_branch_midpoint_reference_only',fraction
    inner=mesh.rest_points_m[mesh.inner_mask]
    origin=np.median(inner,axis=0)
    normal=np.array([0.,0.,1.])
    return origin,normal,'fallback_global_z_unregistered',None


def mesh_plane_areas(mesh, predicted, fem):
    origin,normal,selection,fraction=reference_plane(mesh)
    # Same plane in reference/world coordinates for both fields.
    fem_area=plane_area(fem,mesh.pressure_triangles,origin,normal)*1e6
    predicted_area=plane_area(predicted,mesh.pressure_triangles,origin,normal)*1e6
    valid=bool(np.isfinite(fem_area) and np.isfinite(predicted_area))
    return {
        'section_plane_origin_m':origin.tolist(), 'section_plane_normal':normal.tolist(),
        'section_area_method':'fixed_plane_lumen_intersection',
        'section_plane_selection':selection,'section_axis_fraction':fraction,
        'section_plane_selected_using_prediction_error':False,
        'section_matches_clinical_CMR_plane':False,
        'section_status':'closed_contours' if valid else 'unavailable_open_or_degenerate_contour',
        'fem_section_area_mm2':float(fem_area) if np.isfinite(fem_area) else None,
        'xpbd_section_area_mm2':float(predicted_area) if np.isfinite(predicted_area) else None,
    }
