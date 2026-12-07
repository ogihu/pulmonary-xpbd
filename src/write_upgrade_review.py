"""Produce evidence-based implementation status, never an invented readiness percent."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from .project import unity_inputs


def main():
    root=Path(__file__).resolve().parents[2];out=root/'03_분석결과'/'09_verified_upgrade'
    def read(name):return json.loads((out/name).read_text(encoding='utf-8'))
    tube=read('tube_same_mesh_verification.json');unity=read('unity_python_agreement.json')
    tissue=read('tissue_leave_one_animal_out.json');nonlinear=read('tissue_xpbd_material_verification.json')
    patient=read('patient_54_reference_audit.json');smoke=read('runtime_smoke_check.json')
    population=read('population_profile.json');paired=read('paired_inflation_validation.json')
    patient_bridge=read('patient_unity_agreement.json')
    def optional(name):
        path=out/name
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    fast3d=optional('patient_09_3d_reduced.json');cohort3d=optional('cohort_3d_reduced_audit.json')
    nonlinear3d=optional('patient_09_nonlinear_transient.json');fast_render=optional('patient_reduced_render.json')
    multishape=optional('multishape_validation_summary.json') or {}
    multi_lines=[]
    for case in multishape.get('cases',[]):
        if 'relative_trajectory_l2' in case:detail=f"전체 FEM 수치해 직접 비교 궤적 L2 {case['relative_trajectory_l2']*100:.5f}%"
        elif 'relative_trajectory_l2_upper_bound' in case:detail=f"궤적 L2의 보수적 상한 {case['relative_trajectory_l2_upper_bound']*100:.5f}% (정확한 새 오차 직접 측정 아님)"
        else:detail='전체 동적 비교 완료 자료 없음'
        multi_lines.append(f"환자 {case['patient_id']}: {detail}; 정적 기준 통과={case['static_passed']}; 현재 Unity 배포/일치 검사={case['published_to_Unity']}")
    multi_text='\n'.join(multi_lines) or '여러 형상 검사 자료 없음'
    fast_current=bool(fast_render and fast_render.get('passed') and fast_render.get('input_sha256')==unity_inputs())
    gpu_probe=optional('gpu_driver_3d_probe.json')
    nonlinear_summary=(f"궤적 상대 L2 {nonlinear3d['relative_trajectory_l2']*100:.5f}%, 최대/기준최대 {nonlinear3d['peak_error_over_peak_reference']*100:.5f}%, {nonlinear3d['steps']}단계, 단일 사례" if nonlinear3d else '검증 자료 없음')
    geometry=read('geometry_load_audit.json');projectors=read('patient_projector_benchmark.json')
    coupled_cases=[c for patient_case in projectors['cases'] for c in patient_case['cases'] if c['projector']=='globally_coupled_linear_KKT']
    static_checks=[]
    for pid in sorted(set(population['development_stratum_medoids'].values())):
        path=out/f'patient_{pid:02d}_coupled_static_verification.json'
        if path.exists():
            record=json.loads(path.read_text(encoding='utf-8'))
            static_checks.append({k:record[k] for k in ('patient_id','passed','relative_displacement_error_vs_same_FEM',
                'force_residual_relative','XPBD_wall_seconds','original_PULSE_reproduction_verified','runtime_in_Unity')})
    try:
        rendering=read('runtime_render_performance.json')
        render_current=bool(rendering.get('render_capture_nonblank') and rendering.get('numerical_finite')
            and rendering.get('input_sha256')==unity_inputs())
    except (OSError,ValueError):render_current=False
    tests=sum(int(s.get('tests','0'))-int(s.get('skipped','0')) for s in ET.parse(out/'python_tests.xml').getroot().iter('testsuite'))
    status={'review_date':'2026-10-26','tests_passed':tests,
        'primary_objective':'FEM accuracy versus runtime for pulmonary artery interaction',
        'biological_pulsation_required_for_current_scope':False,
        'patient_Python_Unity_linear_bridge':patient_bridge,
        'primary_3d_reduced_linear_checks':fast3d,
        'cohort_3d_short_probes':cohort3d,
        'full_nonlinear_FEM_transient_comparison':nonlinear3d,
        'current_patient_runtime_measurement':fast_render,
        'patient_runtime_scope':'published_cases_3D_pressure_only_reduced_StVK_current_area_pressure; no_contact_or_clinical_validation',
        'multishape_accuracy_runtime_and_failures':multishape,
        'patient_runtime_measurement_current':fast_current,
        'GPU_full_operator_exploratory_comparison':gpu_probe,
        'offline_static_same_problem_checks':static_checks,
        'pressure_boundary_geometry':{'checked_n':geometry['available_n'],
            'open_rims_on_fixed_ends_n':geometry['pressure_boundaries_checked_n'],
            'additional_review_ids':[r['patient_id'] for r in geometry['cases'] if not r.get('open_rims_only_on_fully_fixed_nodes',False)],
            'closed_engineering_sections_n':geometry['closed_comparable_section_n'],
            'registered_clinical_planes':False},
        'coupled_XPBD_same_linear_dynamic_problem':{
            'maximum_relative_displacement_error':max(c['relative_displacement_error'] for c in coupled_cases),
            'maximum_step_wall_seconds':max(c['projection_and_step_seconds'] for c in coupled_cases),
            'simulated_seconds_per_step':1e-4,'implementation':'Python_offline_only',
            'original_PULSE_equivalence':False,'clinical_validation':False,'novel_algorithm_claimed':False},
        'primary_population':{'n':population['cohort_n'],'development_n':len(population['development_ids']),
            'frozen_retrospective_test_n':len(population['held_out_test_ids']),
            'representative_by_morphology':population['representative_patient_id'],
            'stratum_examples':population['development_stratum_medoids'],
            'selected_by_XPBD_error':False,'mean_mesh_created':False},
        'paired_carotid_diameter_prediction_relative_rmse_median':paired['median_absolute_diameter_relative_rmse'],
        'standalone_project':str(root/'PulseXPBD_Standalone'),
        'same_tet_linear_tube_verified':tube['passed'],
        'python_unity_parity_verified':unity['passed'],'runtime_initialization_verified':smoke,
        'modal_basis_retains_all_free_dofs':tube['modal_count']==tube['free_dofs'] and not tube['modal_truncated'],
        'two_stretch_DOF_HGO_verified':nonlinear['passed'],
        'tissue_held_out_relative_stress_rmse_median':tissue['median_held_out_relative_stress_rmse'],
        'PULSE_prestress_equivalence_verified':False,'patient_wall_motion_validated':False,
        'three_dimensional_HGO_on_patient_mesh_validated':False,
        'render_FPS_measured_for_current_linear_tube':render_current,'patient_short_runtime_check_passed':fast_current,
        'patient_full_visible_performance_study_complete':False,
        'same_subject_pressure_geometry_material':False,
        'historical_33_of_60_are_coordinate_comparison_only':True,
        'submission_readiness':'research_prototype_requires_model_equivalence_and_external_wall_response_validation'}
    (out/'project_upgrade_review.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    text=f'''프로젝트 구현 상태와 부족한 부분 / 2026-10-26

1. 구현된 실행 경로
현재 기본 경로는 끝단만 고정한 3D 축소 압력 모델이다. 모든 노드 Z 고정 경로는 과거 비교용으로 보존한다.
선형 전체 FEM과 축소 좌표의 긴 동적 비교, 비선형 전체 격자 평형·동적 비교는 각각 다른 보고서로 구분한다.
압력 범위 0–10 mmHg, 전환 시간 0.2초를 검증 범위로 명시한다. 접촉은 후속 단계다.
감쇠는 초당 5의 수치 설정으로 exp(-5*dt)를 사용하며 실측 조직 감쇠가 아니다.
주 분석 단위: PULSE 전체 60명. 환자 54에 고정하지 않음.
개발 40명 / 고정 평가 20명: 과거 전체 결과를 본 이력이 있는 후향적 분할이며 외부 검증은 아님.
형상만으로 선정한 개발 집단 대표 사례: {population['representative_patient_id']}번.
소아·성인 대표: {population['development_stratum_medoids']}. 정확도가 좋은 환자를 뽑은 것이 아님.
평균 형상 메쉬는 만들지 않음. 환자별 동일 가중치로 집단 통계를 계산함.
통합 실행: 프로젝트_통합실행.bat (검사 / Unity 실행 / 상태 확인).
통합 검사에서 실제 수행한 Python 시험: {tests}개.
독립 프로젝트: PulseXPBD_Standalone
장면: Assets/Scenes/XPBD.unity
실행 파일: XPBD_독립프로젝트_열기.bat (Unity 편집기에서 열기. 배포용 EXE 아님)
기본 기능: 3D 압력 증분 0–10 mmHg / 0.2초 전환 / 비선형 모델은 전체 FEM 비교 통과 시 활성화.
보조 관 검사에서만 정적 20 mmHg / 반복 가압 / PAP 구간 입력 기능을 보존한다.
PAP 입력은 기본 환자 시뮬레이션의 생체 검증 자료가 아니다.
기존 PulseOrganSim의 환자 54 화면은 저장된 변위 재생으로 보존했다.
두 경로는 같은 완성 상태가 아니다.

2. 보존한 보조 검증의 정확도 (현재 환자 모델의 수치와 구분)
같은 72노드·144사면체 선형 관: FEM 대 노드 기반 XPBD 상대 변위 오차 {tube['relative_displacement_rmse']*100:.5f}%.
자유 노드 힘 잔차 {tube['force_residual_relative']*100:.5f}%.
고속화 경로: 전체 {tube['modal_count']}개 자유도를 보존한 모드 좌표 XPBD. 모드 절단 없음.
동일 격자 implicit FEM 한 단계와 차이 {tube['modal_single_step_vs_implicit_FEM_relative_error']:.3g} (무차원 상대오차).
Unity 대 Python 모드 좌표 50단계 변위 차이 {unity['modal_fifty_step_relative_error']:.3g}.
독립 Unity의 컴파일, 초기화, 물리 시간 진행, PAP 로드 검사는 통과했다.
현재 선형 관 렌더 루프 측정 자료의 유효 여부: {render_current}. 환자 전체 모델 FPS 검증과는 별도.

3. 보조 관 속도 범위 (현재 환자 실행 성능과 구분)
모드 좌표 물리 계산 5,000단계, 모델 시간 {unity['modal_simulated_seconds']:.3f}초:
이 컴퓨터의 Unity 편집기 자동 검사에서 {unity['modal_5000_step_wall_seconds']:.6f}초 소요.
렌더링·입력·UI와 모드 기저 사전 계산 시간은 이 숫자에 포함되지 않는다.
따라서 이 숫자를 전체 환자 혈관 FPS 또는 임상 실시간 성능으로 쓰지 않는다.
모드 좌표는 이번 선형 관에만 정확히 적용된다. 유한 변형 HGO 모델에 그대로 적용할 수 없다.

4. 기존 환자 결과를 다시 보는 이유
아래 환자 54 값은 이전 진단 기록이며 현재 연구의 중심 환자를 의미하지 않는다.
기존 환자 54 XPBD 저장해와 PULSE 좌표 비교: 상대 RMSE {patient['old_xpbd_vs_PULSE_relative_rmse']*100:.2f}%.
새 사면체 선형 FEM 기준해와 PULSE: {patient['same_tet_reference_vs_PULSE_relative_rmse']*100:.2f}%.
새 기준해는 기준면 증분 압력·초기 응력 미구현이므로 원본 PULSE와 동일 문제라고 단정하지 않는다.
환자 54에서 초기 응력 없이 총압 20 mmHg를 가한 민감도 시험 오차는 {patient['load_sensitivity']['total_pressure_no_prestress_vs_PULSE_relative_rmse']*100:.2f}%.
이 값은 압력 해석에 민감함을 보이는 진단이며, 원본 초기 응력 절차를 재현했다는 뜻이 아니다.
환자별 최적 배율은 진단에만 저장하며 솔버 보정에 사용하지 않는다.
이 차이 때문에 “14%면 실제 생체도 잘 맞는다” 또는 “사면체 분할 때문에 더 개선 불가”라고 쓰면 안 된다.
초기 응력, 기준 형상, 압력 부과 방식, 원본 경계를 먼저 같은 문제로 맞춰야 한다.
기존 33명 통과와 사후 30명은 좌표 비교의 과거 결과이며 새 힘 평형 검증 통과 집단이 아니다.
과거 고정 z 중앙 평면은 열린 끝단을 가로질러 면적 계산이 불가능했다.
현재는 기준 형상의 RVOT→분지 끝단 중점 방향으로 정한 고정 평면을 사용해 60명 모두 닫힌 단면을 확보했다.
예측 오차로 측정면을 고르지 않는다. 임상 PC-CMR 측정면에 등록한 것은 아니다.
압력면 경계 검사: 58명은 열린 테두리가 모두 고정점에 있고, 3·28번은 추가 확인 대상이다.
두 환자를 통계에서 제외하거나 자유 경계에 임의의 면을 덧붙이지 않는다.
볼록껍질로 빈 공간을 메워 임의의 좋은 면적 숫자를 만들지 않는다.

5. 조직 데이터의 적용 상태
새 공개 자료: KU Leuven 3SI2PR의 동일 양 경동맥 재료·형상·압력–직경 실험 5사례.
압력–직경 자료에 재보정하지 않은 GOH 예측 직경 상대 RMSE 중앙값 {paired['median_absolute_diameter_relative_rmse']*100:.2f}%.
이 결과는 경동맥의 교차 하중 검증이며 폐동맥 환자 또는 XPBD 오차가 아니다.
추가로 KU Leuven LGZZE4에서 별도 폐동맥 링 6표본의 힘–변위 자료를 확보했다.
사람 환자의 압력–벽 움직임 짝 자료를 확보한 것은 아니다.
양 4마리의 A/B 8표본을 동물 단위로 나눈 4회 교차검증.
단순 HGO 모델의 보지 않은 표본 응력 상대 RMSE 중앙값 {tissue['median_held_out_relative_stress_rmse']*100:.2f}%.
2자유도 이축 XPBD는 동일 재료의 Newton 해와 수치 시험 3개를 통과했다.
그러나 실제 측정 곡선의 26% 수준 차이는 남아 있다. 수치해 오차와 재료모델 오차를 혼동하지 않는다.
아직 이 재료를 환자 3D 메쉬나 독립 선형 관에 적용하지 않았다.

6. 실제처럼 작용하기 위해 추가로 필요한 것
많은 서로 무관한 데이터셋보다, 한 검증 사례에 연결되는 압력–직경/면적·두께 자료가 우선이다.
필수 변수: 기준 반경·벽 두께·축 구속 또는 축 신장·압력·측정한 직경/면적·기준 상태.
환자별 검증을 하려면 같은 환자의 영상/윤곽·측정면 좌표·동기화 정보·압력이 필요하다.
압력에 따른 벽 변형만 목표라면 판막·혈류·4D flow가 모두 먼저 필요한 것은 아니다.
역류·판막 장착·혈류 결과를 주장하려면 그때 해당 구조·유량 자료와 연성 계산을 추가한다.
실측 PAP는 다른 환자 하중이다. 조직 자료도 다른 종이다. 합쳐서 특정 환자 디지털트윈이라 부르지 않는다.

7. 저널 수준을 높일 다음 순서
현재 3D 기본 경로는 모든 노드 Z 고정을 해제했다. 끝단 XYZ 고정은 유지한다.
비선형 전체 FEM 동적 비교 결과: {nonlinear_summary}.
여러 형상의 현재 결과:
{multi_text}
현재 환자 실행 검사 지문 일치 여부: {fast_current}.
실행 시험별 길이·형상·통과 여부는 multishape_validation_summary.json의 runtime_runs에서 확인한다.
환자 9의 실제 20분 반복 실행과 형상별 단기 시험을 같은 길이의 집단 장시간 시험으로 합치지 않는다.
렌더링은 숨김 창/오프스크린 카메라 기준이며 실제 마우스→화면 지연이나 전체 60명 FPS 검증은 아니다.
GPU 비교는 전체 3D 선형 한 단계의 CPU CG 대 GPU SpMV+CPU CG다. 실제 기본 실행의 물리 계산은 CPU 축소 경로다.
추가 구현: 환자 형상에서 동일 선형 문제의 국소 투영과 전체 KKT 연립해를 비교했다.
전체 연립 경로의 최대 변위 상대 차이 {max(c['relative_displacement_error'] for c in coupled_cases):.3g}.
이는 한 동적 단계의 같은 선형 FEM 비교이며 PULSE 정적 재현 오차나 생체 오차가 아니다.
계산 시간은 단계당 최대 {max(c['projection_and_step_seconds'] for c in coupled_cases):.3f}초이고, 모델 시간은 0.0001초라 실시간 환자 경로로 쓰기에는 느리다.
환자 선형 연립 경로를 Python에서 바이너리로 내보내고 Unity C#에서 같은 연산자로 계산한다.
환자 {patient_bridge['patient_id']}에서 압력 변경·노드 외력 포함 3단계 Python–Unity 상대 차이 {patient_bridge['relative_displacement_error']:.3g}.
전체 노드 Z 고정·초기 응력 0·기준면 고정 하중의 공학 시험이다. 전체 3D 벽 운동이나 실시간 계산 검증은 아니다.
이 선형 KKT 연립 문제는 implicit FEM과 수학적으로 동등하므로 독창적인 새 알고리즘이라고 주장하지 않는다.
(1) 축약 모델의 시간 간격 검사는 추가했지만, 전체 FEM의 독립 메시·시간 간격 수렴 및 실측 감쇠 식별은 아직 별도 과제다.
(2) 끝단만 고정한 3D 비선형·현재 면적 압력은 구현했다. 면 접촉은 사용자의 요청대로 후속 단계다.
(3) 현재 형상별 보강과 이미 확인한 압력 조건은 개발/탐색 검증이다. 외부 표본이나 보지 않은 조건의 독립 검증은 별도다.
(4) 같은 오차 수준에서 기존 노드 XPBD·축소모델·기준 FEM의 시간과 메모리를 비교.
(5) 물리적 타당성 주장을 위해 최소 한 압력–직경/면적 실험으로 외부 검증.
원본 PULSE를 재현한다고 주장하려면 별도로 초기 응력·압력 갱신 조건을 맞춰야 한다.
생체 박동 재현은 현재 연구 목표의 필수 통과 조건이 아니며 추후 기능으로 둔다.
현재는 재현 가능한 연구용 검증 프로토타입이다. 임상 폐동맥 재현 또는 수술 예측 완료 상태는 아니다.
논문 충족도를 임의 퍼센트로 제시하지 않는다. 새로운 방법의 기여와 독립 검증이 심사에서 필요하다.
'''
    destination=root/'00_먼저보기'/'현재_구현상태와_남은작업_20261026.txt'
    destination.write_text(text,encoding='utf-8-sig')
    print(destination)


if __name__=='__main__':main()
