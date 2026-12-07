import sys
import numpy as np
import pytest
from src.initialization_observer import InitializationObserver, reference_initialization_observer
from src.p2_dynamic import QuadraticDynamic
from src.balanced_tube_mesh import mesh


def test_reference_stage_logging_preserves_initialization_and_loaded_solution():
    records=[]
    expected=QuadraticDynamic(*mesh(1,1,2))
    with reference_initialization_observer(records.append) as observer:
        with observer.stage('reference_initialization'):
            actual=QuadraticDynamic(*mesh(1,1,2))
    assert sys.gettrace() is None
    expected.advance(27.7754933333333)
    actual.advance(27.7754933333333)
    np.testing.assert_array_equal(actual.u,expected.u)
    np.testing.assert_array_equal(actual.v,expected.v)
    for stage in ('quadratic_mesh_expansion','P1_auxiliary_matrix','runtime_buffer_allocation','consistent_mass_cache'):
        events=[r for r in records if r['initialization_stage']==stage]
        assert [r['initialization_event'] for r in events]==['begin','returned']
        assert events[0]['stage_seconds'] is None
        assert events[0]['stage_memory_delta_bytes'] is None
        assert events[-1]['stage_seconds']>=0
        assert events[-1]['memory']['private_bytes']>0


def test_failed_stage_keeps_failure_and_restores_trace():
    records=[]
    observer=InitializationObserver(records.append,sample=lambda:{'private_bytes':10,'working_bytes':8})
    with pytest.raises(ValueError), observer:
        with observer.stage('allocation'):
            raise ValueError('test failure')
    assert sys.gettrace() is None and not observer.active
    assert records[-1]['initialization_event']=='failed'
    assert records[-1]['stage_memory_delta_bytes']=={'private_bytes':0,'working_bytes':0}
