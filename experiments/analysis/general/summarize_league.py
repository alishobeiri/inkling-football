"""Summarize completed seed cohorts and keep partial results separate."""
from pathlib import Path
from collections import Counter
import argparse,json
ROOT=Path(__file__).resolve().parents[1]/'runs/reliability'
p=argparse.ArgumentParser();p.add_argument('--min-seed',type=int,default=42);p.add_argument('--max-seed',type=int,default=57)
p.add_argument('--save',action='store_true');a=p.parse_args()
seeds=list(range(a.min_seed,a.max_seed+1))
rows=[]
for folder in sorted(ROOT.glob('v[0-9]*')):
    scores={}
    for f in folder.glob('progress-*.json'):
        seed=int(f.stem.split('-')[-1])
        progress=json.loads(f.read_text())
        if seed in seeds and progress['finished']:scores[seed]=progress['score']
    if not scores:continue
    matches=sorted(scores)
    w=sum(x>y for x,y in scores.values());d=sum(x==y for x,y in scores.values());l=len(scores)-w-d
    against=sum(y for x,y in scores.values());clean=sum(y==0 for x,y in scores.values());clean_wins=sum(x>0 and y==0 for x,y in scores.values())
    rows.append(dict(candidate=folder.name,seeds=matches,complete=matches==seeds,wins=w,draws=d,losses=l,clean_sheets=clean,clean_wins=clean_wins,goals_for=sum(x for x,y in scores.values()),goals_against=against))
ranked=sorted((r for r in rows if r['complete']),key=lambda r:r['goals_for']-r['goals_against'],reverse=True)
print('Completed panel',a.min_seed,a.max_seed)
for r in ranked[:12]:print(r['candidate'],f"{r['wins']}W {r['draws']}D {r['losses']}L",f"GF {r['goals_for']} GA {r['goals_against']}",f"clean wins {r['clean_wins']} clean sheets {r['clean_sheets']}")
if a.save:(ROOT/f'development-{a.min_seed}-{a.max_seed}.json').write_text(json.dumps(rows,indent=2)+'\n')
