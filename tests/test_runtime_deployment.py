from pathlib import Path
import pytest
from src import runtime_deployment as deployment


def test_failed_case_is_withheld_without_touching_other_models(tmp_path,monkeypatch):
    code=tmp_path/'code';code.mkdir();source=tmp_path/'source';target=tmp_path/'unity';ext=tmp_path/'reports';ext.mkdir()
    monkeypatch.setattr(deployment,'CODE',code);monkeypatch.setattr(deployment,'SOURCE',source)
    monkeypatch.setattr(deployment,'TARGET',target);monkeypatch.setattr(deployment,'EXT',ext)
    locations=[source/'Models',target/'Assets'/'StreamingAssets'/'Models',target/'Build'/'PulmonaryResearch_Data'/'StreamingAssets'/'Models']
    for folder in locations:
        folder.mkdir(parents=True)
        for name in ('PatientNonlinear_15.bytes','PatientNonlinear_15.health.bytes','PatientNonlinear_42.bytes'):(folder/name).write_bytes(name.encode())
    archive=deployment.quarantine15()
    assert len(list(archive.iterdir()))==6
    for folder in locations:
        assert not (folder/'PatientNonlinear_15.bytes').exists()
        assert (folder/'PatientNonlinear_42.bytes').read_bytes()==b'PatientNonlinear_42.bytes'


def test_deployment_refuses_path_outside_project(tmp_path,monkeypatch):
    root=tmp_path/'project';root.mkdir();ext=root/'reports';ext.mkdir();source=tmp_path/'outside';source.mkdir()
    monkeypatch.setattr(deployment,'CODE',root/'code');monkeypatch.setattr(deployment,'EXT',ext)
    monkeypatch.setattr(deployment,'SOURCE',source)
    with pytest.raises(ValueError):deployment.quarantine15()
