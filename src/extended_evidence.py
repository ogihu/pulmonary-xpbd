"""Scientific acceptance is stricter than a completed process or a saved pass flag."""
import math
from .reference_provenance import reference_current
from .nonlinear_reduced import physics_recipe_digest


def repeated_reference_valid(report,patient,cycles=5):
    def bounded(value,upper):
        return isinstance(value,(int,float)) and math.isfinite(value) and 0<=value<=upper
    rows=report.get('cycles_report',[])
    return bool(report.get('state')=='complete' and report.get('passed') is True
        and report.get('patient_id')==patient and report.get('seconds')==cycles
        and report.get('steps')==cycles*240 and report.get('dt_seconds')==1/240
        and report.get('full_state_reset_between_cycles') is False
        and report.get('physics_recipe_sha256')==physics_recipe_digest() and reference_current(report)
        and bounded(report.get('relative_trajectory_l2'),.01)
        and bounded(report.get('peak_error_over_peak_reference'),.01)
        and bounded(report.get('minimum_FEM_jacobian'),math.inf) and report['minimum_FEM_jacobian']>0
        and [r.get('cycle') for r in rows]==list(range(1,cycles+1))
        and all(bounded(r.get('relative_trajectory_l2'),.01) for r in rows))
