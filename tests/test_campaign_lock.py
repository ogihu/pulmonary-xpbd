import pytest
from src.campaign_lock import exclusive_campaign,wait_for_exclusive


def test_duplicate_campaign_rejected_and_released(tmp_path):
    path=tmp_path/'campaign.lock'
    with exclusive_campaign(path):
        with pytest.raises(RuntimeError,match='already running'):
            with exclusive_campaign(path):pass
    with exclusive_campaign(path):pass


def test_failed_campaign_releases_lock(tmp_path):
    path=tmp_path/'campaign.lock'
    with pytest.raises(ValueError):
        with exclusive_campaign(path):raise ValueError('failed step')
    with exclusive_campaign(path):pass


def test_workload_gate_times_out_instead_of_overlapping(tmp_path):
    path=tmp_path/'workload.lock'
    with exclusive_campaign(path):
        with pytest.raises(TimeoutError):
            with wait_for_exclusive(path,timeout_seconds=0):pass
    with wait_for_exclusive(path,timeout_seconds=0):pass
