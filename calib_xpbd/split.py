"""Patient-level split derived from the frozen 2026-10-26 population profile.

Development 40 -> calibration 30 + validation 10 (stratified adult/pediatric).
Patients already used for tuning stay in calibration. Test 20 -> retrospective
hold-out 17 + previously used test patients 2, 15, 54 reported separately.
All 60 patients' historical outcomes were examined before this split, so the
hold-out is a retrospective frozen evaluation set, not unseen external data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT

PROFILE = PROJECT_ROOT / '03_분석결과' / '09_verified_upgrade' / 'population_profile.json'
FORCED_CALIBRATION = (1, 3, 4, 9, 42, 52)
USED_TEST = (2, 15, 54)
VALIDATION_SIZE = 10
SEED = 20261103


def make_split(profile_path: Path = PROFILE) -> dict:
    raw = profile_path.read_bytes()
    profile = json.loads(raw.decode('utf-8'))
    group = {int(c['patient_id']): c['group'] for c in profile['cases']}
    dev = sorted(int(i) for i in profile['development_ids'])
    test = sorted(int(i) for i in profile['held_out_test_ids'])
    if len(dev) != 40 or len(test) != 20 or set(dev) & set(test):
        raise ValueError('Unexpected frozen split sizes')
    if not set(FORCED_CALIBRATION) <= set(dev) or not set(USED_TEST) <= set(test):
        raise ValueError('Forced or used patients are not where the frozen split puts them')
    rng = np.random.default_rng(SEED)
    validation = []
    groups = sorted({group[i] for i in dev})
    quotas = {g: int(round(VALIDATION_SIZE * sum(group[i] == g for i in dev) / len(dev))) for g in groups}
    if sum(quotas.values()) != VALIDATION_SIZE:
        raise ValueError(f'Stratified quotas do not sum to {VALIDATION_SIZE}: {quotas}')
    for g in groups:
        pool = [i for i in dev if group[i] == g and i not in FORCED_CALIBRATION]
        validation += sorted(int(i) for i in rng.choice(pool, size=quotas[g], replace=False))
    validation = sorted(validation)
    calibration = sorted(set(dev) - set(validation))
    holdout = sorted(set(test) - set(USED_TEST))

    def counts(ids):
        return {g: sum(group[i] == g for i in ids) for g in groups}
    return {
        'source_profile': str(profile_path), 'source_profile_sha256': hashlib.sha256(raw).hexdigest(),
        'seed': SEED, 'unit': 'patient (all E, pressure and budget conditions of a patient stay together)',
        'calibration_ids': calibration, 'validation_ids': validation,
        'retrospective_holdout_ids': holdout, 'previously_used_test_ids_reported_separately': list(USED_TEST),
        'forced_into_calibration_previously_tuned': list(FORCED_CALIBRATION),
        'group_counts': {'calibration': counts(calibration), 'validation': counts(validation),
                         'retrospective_holdout': counts(holdout)},
        'holdout_status': 'retrospective_frozen_evaluation_historical_outcomes_already_examined',
        'holdout_rule': 'evaluate once, after method, budgets, thresholds and code digest are frozen',
    }


def assign(patient_id: int, split: dict) -> str:
    for key, label in (('calibration_ids', 'calibration'), ('validation_ids', 'validation'),
                       ('retrospective_holdout_ids', 'retrospective_holdout'),
                       ('previously_used_test_ids_reported_separately', 'used_test_separate')):
        if int(patient_id) in split[key]:
            return label
    raise KeyError(patient_id)
