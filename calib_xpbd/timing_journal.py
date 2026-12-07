"""Durable timing observations, matched by identity and (round, configuration)."""
import json
from pathlib import Path
from .runtime_storage import atomic_json


class TimingJournal:
    def __init__(self, path, identity):
        self.path = Path(path)
        # JSON canonicalization also normalizes tuples in caller-owned identity.
        identity = json.loads(json.dumps(identity, sort_keys=True))
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding='utf-8'))
            if self.data['identity'] != identity:
                raise ValueError('Timing checkpoint identity mismatch')
        else:
            self.data = {'identity': identity, 'observations': [], 'sessions': 0}
        self.data['sessions'] += 1
        atomic_json(self.path, self.data)

    def get(self, round_index, key):
        return next((x for x in self.data['observations']
                     if x['round'] == round_index and x['key'] == list(key)), None)

    def add(self, round_index, key, observation):
        if self.get(round_index, key) is not None:
            raise ValueError('Timing observation already exists')
        self.data['observations'].append(dict(observation, round=round_index, key=list(key)))
        atomic_json(self.path, self.data)
