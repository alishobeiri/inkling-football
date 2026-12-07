"""Track an early passing decision from identical states to the actual release, recipient and whistle."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
import json,sys
from compare_early_onside import OUT
from compare_regain_matches import SEEDS
from match_store import load_match,save
from onside_passing import margin
from tactical_context import xy

def event(rows,i,who,calls):
    s=rows[i]['state'];n=s['active'];release=None;first=None;owned=0;end=None;stayed=True
    for t in range(i+1,min(i+131,len(rows))):
        a,b=rows[t-1]['state'],rows[t]['state'];side,shirt=b['possession'];v=xy(b['ball_direction'])
        if release is None and side==-1 and dist(v,xy(a['ball_direction']))*54.4>.42 and hypot(*v)*54.4>.7 and t-i<=24:
            release=dict(tick=t-1,delay=t-1-i,recipient_margin_m=round(margin(a,who),2))
        if b['score']!=s['score']:
            if first is None:first='goal' if b['score'][0]>s['score'][0] else 'conceded'
            end=t;break
        if stayed and (t-1 in calls or b['mode']!='normal' or side==1):
            stayed=False
            if first is None:first='offside' if t-1 in calls else 'intercepted' if side==1 and b['mode']=='normal' else 'stoppage'
        if stayed and side==0:
            owned+=1
            if shirt!=n and first is None:first='named receiver' if shirt==who else 'another teammate'
        if not stayed and release is None:release=False
        end=t
    return dict(receiver=first or 'still carrying',controlled_ticks=owned,release=release,
                gf=rows[end]['state']['score'][0]-s['score'][0],ga=rows[end]['state']['score'][1]-s['score'][1])

def one(arg):
    stage,seed=arg;root=OUT/stage;ms=['usual','early'];games={m:load_match(root/'medium'/m/f'match-{seed}.json') for m in ms}
    rs={m:g['decisions']+[dict(state=g['final_state'])] for m,g in games.items()}
    refs={m:{e['decision'] for e in json.loads((root/'referee'/f'medium-{m}-match-{seed}.json').read_text())['offsides'] if e['awarded_to']==1} for m in ms}
    early=rs['early']
    i=next((j for j,r in enumerate(early[:-1]) if r['reply']!=rs['usual'][j]['reply']),None)
    if i is None:return None
    from early_onside_pass import window
    r=early[i];f=window(early,i);assert r['reply']=='p' and r['early_reply']==rs['usual'][i]['reply'] and r['state']==rs['usual'][i]['state'] and f
    return dict(seed=seed,tick=i,**f,score=r['state']['score'],original=r['early_reply'],outcomes={m:event(rs[m],i,f['target'],refs[m]) for m in ms})
def main(stage):
    with ProcessPoolExecutor(max_workers=2) as pool:rs=[r for r in pool.map(one,[(stage,s) for s in SEEDS[stage]]) if r]
    counts={}
    for m in ('usual','early'):
        c=Counter()
        for r in rs:
            e=r['outcomes'][m];c[e['receiver']]+=1
            for k in ('controlled_ticks','gf','ga'):c[k]+=e[k]
        counts[m]=c
    save(OUT/stage/'first-passing-windows.json',dict(method="At the first different action in each paired game, follow both trajectories for up to 13 simulated seconds. Identify the first touch by a teammate, opponent possession, goal, referee-confirmed offside or other restart. Count controlled ticks over the original spell. For detectable kicks estimate the release from the onset of loose high-speed motion; the referee remains authoritative on offsides.",counts=counts,events=rs))
    print(counts,flush=True)
if __name__=='__main__':main(sys.argv[1])
