import json
from src import validation_summary as summary


def test_summary_includes_additional_validation_anatomy(tmp_path,monkeypatch):
    out=tmp_path/'09';out.mkdir();ext=tmp_path/'10_extended_verification';ext.mkdir()
    (out/'multi_anatomy_campaign.json').write_text(json.dumps({'planned_ids':[9,42,15]}))
    (ext/'extended_campaign_progress.json').write_text(json.dumps({'plan':{'patients':[15,9,42,52]}}))
    monkeypatch.setattr(summary,'OUT',out);monkeypatch.setattr(summary,'SOURCE',tmp_path/'source')
    monkeypatch.setattr(summary,'TARGET',tmp_path/'unity');monkeypatch.setattr(summary,'unity_inputs',lambda:{})
    summary.main()
    rows=json.loads((out/'multishape_validation_summary.json').read_text())['cases']
    assert {row['patient_id'] for row in rows}=={9,15,42,52}
    assert not next(row for row in rows if row['patient_id']==52)['original_campaign_full_dynamic_planned']
    assert not any(row['repeated_cycle_validation']['accepted_current_model'] for row in rows)
