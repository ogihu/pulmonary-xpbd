"""Score 03_분석결과/progress_tasks.json; a reached stage scores only when its evidence file (and #key) exists."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];STAGES=['not_started','implemented','tested','verified','deployed']


def evidence_problem(task):
    reference=(task.get('evidence') or '').strip()
    if not reference:return 'no evidence path'
    path,_,key=reference.partition('#');file=ROOT/path
    if not path or not file.is_file():return f'not a file: {path}'
    if key:
        try:node=json.loads(file.read_text(encoding='utf-8'))
        except ValueError:return f'not JSON: {path}'
        for part in key.split('.'):
            if not isinstance(node,dict) or part not in node:return f'missing key #{key} in {path}'
            node=node[part]
    return None


def score(task):
    reached,target=STAGES.index(task['stage']),STAGES.index(task['target'])
    if reached==0 or evidence_problem(task):return 0.
    return 1. if reached>=target else .5


def main():
    data=json.loads((ROOT/'03_분석결과'/'progress_tasks.json').read_text(encoding='utf-8'));tasks=data['tasks']
    ids=[t['id'] for t in tasks]
    if len(set(ids))!=len(ids):raise SystemExit('duplicate task id')
    withheld={t['id']:evidence_problem(t) for t in tasks if t['stage']!='not_started' and evidence_problem(t)}
    areas={}
    for t in tasks:
        for a in t['areas']:areas.setdefault(a,[]).append(score(t))
    total=sum(score(t) for t in tasks)
    print(json.dumps({'version':data.get('version'),'tasks':len(tasks),'score':total,'progress':round(total/len(tasks),4),
        'in_progress':[t['id'] for t in tasks if t.get('in_progress')],'score_withheld_missing_evidence':withheld,
        'by_area':{a:f'{sum(v)}/{len(v)}' for a,v in areas.items()},
        'milestones':{k:f"{sum(score(t) for t in tasks if t['id'] in m['tasks'])}/{len(m['tasks'])}" for k,m in data['milestones'].items()}},
        indent=1,ensure_ascii=False))


if __name__=='__main__':main()
