"""Distinguish preventing a whistle at the first disputed pass from changes later in the game."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json,sys
from compare_long_offsides import OUT as BROAD
from compare_situational_long import OUT as SELECT
from compare_early_onside import OUT as EARLY
from compare_regain_matches import SEEDS
from match_store import load_match,save
from pair_lead_pass_decisions import outcome
from review_loft_concessions import origin

def one(args):
    root,stage,arm,seed=args
    sides=['usual',arm];games={m:load_match(root/stage/'medium'/m/f'match-{seed}.json') for m in sides}
    rs={m:g['decisions']+[dict(state=g['final_state'])] for m,g in games.items()}
    i=next((i for i,(l,r) in enumerate(zip(rs['usual'][:-1],rs[arm][:-1])) if l['reply']!=r['reply']),None)
    if i is None:return
    s=rs[arm][i]['state'];assert s==rs['usual'][i]['state']
    results={}
    for m in sides:
        p=root/stage/'referee'/f'medium-{m}-match-{seed}.json'
        if m=='usual' and not p.exists():p=EARLY/stage/'referee'/p.name
        if not p.exists() and m=='usual':
            from audit_referee_offsides import inspect
            fallback=root/stage/'referee'/f'medium-usual-match-{seed}.json'
            save(fallback,inspect(root/stage/'medium/usual'/f'match-{seed}.json'));p=fallback
        wh={w['decision'] for w in json.loads(p.read_text())['offsides'] if w['awarded_to']==1}
        r=outcome(rs[m],i,wh)
        t=min(i+130,len(rs[m])-1);end=rs[m][t]['state']['score'];results[m]=dict(first=r,delta13=[end[j]-s['score'][j] for j in (0,1)],whistles=len(wh),
            goals_against=[dict(tick=j,origin=origin(rs[m],j)['kind']) for j in range(i+1,len(rs[m])) if rs[m][j]['state']['score'][1]>rs[m][j-1]['state']['score'][1]])
    return dict(seed=seed,tick=i,ball=s['ball'],score=s['score'],choice=[rs[m][i]['reply'] for m in sides],results=results)

def run(stage,arm):
    root=BROAD if arm=='review' else SELECT
    with ProcessPoolExecutor(max_workers=2) as pool:rs=[r for r in pool.map(one,[(root,stage,arm,s) for s in SEEDS[stage]]) if r]
    counts={}
    for m in ('usual',arm):
        cnt=Counter()
        for r in rs:
            a=r['results'][m];cnt[a['first'][0]]+=1;cnt['gf13']+=a['delta13'][0];cnt['ga13']+=a['delta13'][1]
        counts[m]=cnt
    save(root/stage/(arm+'-changed-passes.json'),dict(positions=len(rs),counts=counts,events=rs));print(arm,counts,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
