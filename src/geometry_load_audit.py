"""Check pressure boundary completeness and fixed reference sections for all cases."""
from pathlib import Path
import json
import numpy as np
import yaml
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,result_path,read_unstructured_grid,grid_points_m
from .section_metrics import mesh_plane_areas


def boundary_quality(faces,fixed):
    edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    unique,count=np.unique(edges,axis=0,return_counts=True)
    border=unique[count==1]
    unrestrained=int(np.count_nonzero(~np.all(fixed[border],axis=1)))
    return {'pressure_triangles':len(faces),'boundary_edges':len(border),
        'boundary_edges_not_fully_fixed':unrestrained,'nonmanifold_edges':int((count>2).sum()),
        'open_rims_only_on_fully_fixed_nodes':unrestrained==0 and not np.any(count>2)}


def main():
    root=Path(__file__).resolve().parents[2];cfg_path=root/'02_분석코드'/'config.yaml'
    data=dataset_root(cfg_path,yaml.safe_load(cfg_path.read_text(encoding='utf-8')))
    records=[]
    for patient in range(1,61):
        record={'patient_id':patient}
        try:
            mesh=build_xpbd_mesh(data,patient)
            quality=boundary_quality(mesh.pressure_triangles,mesh.fixed_mask)
            fem=grid_points_m(read_unstructured_grid(result_path(data,patient,206,20)))
            path=root/'03_분석결과'/'02_4.1-4.3_단일예제'/f'patient_{patient:02d}'/f'XPBD_PATIENT_{patient:02d}_MODULUS_206_PRESSURE_20.vtk'
            old=grid_points_m(read_unstructured_grid(path))
            record.update(status='available',**quality,**mesh_plane_areas(mesh,old,fem))
        except Exception as error:record.update(status='unavailable',reason=str(error))
        records.append(record)
    valid=[r for r in records if r['status']=='available']
    summary={'cohort_n':60,'available_n':len(valid),'unavailable_n':60-len(valid),
        'pressure_boundaries_checked_n':sum(r['open_rims_only_on_fully_fixed_nodes'] for r in valid),
        'closed_comparable_section_n':sum(r['section_status']=='closed_contours' for r in valid),
        'clinical_measurement_planes_registered':False,'solver_rerun':False,'cases':records}
    (root/'03_분석결과'/'09_verified_upgrade'/'geometry_load_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
