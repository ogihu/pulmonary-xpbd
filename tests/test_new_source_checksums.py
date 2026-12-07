import pytest
from src.audit_open_sources import BASE,verify_manifest


@pytest.mark.parametrize('name,count',[('KU_Leuven_3SI2PR',4),('KU_Leuven_LGZZE4',10),('RoyalSociety_Postnatal_32088095',1)])
def test_official_downloads_match_original_checksums(name,count):
    assert verify_manifest(BASE/name)==count
