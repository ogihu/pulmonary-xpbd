"""Withhold generated patient15 runtime assets if deployment checks fail."""
from datetime import datetime,timezone
from .project import CODE,SOURCE,TARGET
from .extended_reference_run import EXT


def quarantine15():
    root=CODE.parent.resolve();folder=EXT/('quarantine_patient15_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));folder.mkdir()
    locations={'source':SOURCE/'Models','project':TARGET/'Assets'/'StreamingAssets'/'Models',
        'player':TARGET/'Build'/'PulmonaryResearch_Data'/'StreamingAssets'/'Models'}
    for role,location in locations.items():
        for name in ('PatientNonlinear_15.bytes','PatientNonlinear_15.health.bytes'):
            src=(location/name).resolve();src.relative_to(root)
            if src.exists():src.rename(folder/(role+'_'+name))
    return folder
