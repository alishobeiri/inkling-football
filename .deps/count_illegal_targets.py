"""Measure how many remaining actual pass requests target a runner persistently beyond the line."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
from compare_leading_offsides import OUT
from match_store import load_match,save
from moving_offside import projection
from offside_attempt import initial_request
from onside_passing import POWER,margin
from passing_targets import held_key,receivers,receiver_on_heading
from phase_controls import options
from protected_pass import turn

def risky(rows,i,k):
    if k not in POWER or not initial_request(rows,i):return
    s=rows[i]['state'];n=s['active'];h=held_key(s)
    if not n or not h:return
    pitch=receivers(s,rows[i-1]['state'] if i else None);shirt,x,y=receiver_on_heading(*pitch,h,POWER[k])
    if not shirt or (x-pitch[0])*54.4<2:return
    now=margin(s,shirt);near=projection(s,shirt,4);late=projection(s,shirt,8)
    if min(now,near,late)<.65:return
    alt=turn(s)
    if alt is None:return
    return dict(shirt=shirt,margin=late,k=alt,group='beyond',distance=dist(pitch[:2],(x,y))*54.4)

def one(args):
    p,ff=args;g=load_match(p);rs=g['decisions']+[dict(state=g['final_state'])]
    calls={w['decision'] for w in json.loads(ff.read_text())['offsides'] if w['awarded_to']==1}
    out=[]
    for i,r in enumerate(rs[:-1]):
        f=risky(rs,i,r['reply'])
        if f is None:continue
        n=r['state']['active'];score=r['state']['score'];tag='unresolved'
        for j in range(i+1,min(len(rs),i+56)):
            s=rs[j]['state'];side,num=s['possession']
            if j-1 in calls:tag='offside';break
            if s['mode']!='normal' or s['score']!=score:tag='stoppage';break
            if side==1:tag='intercepted';break
            if side==0 and num!=n:tag='named receiver' if num==f['shirt'] else 'another teammate';break
        out.append(dict(seed=g['seed'],tick=i,key=r['reply'],observed=tag,**f))
    return out
def main():
    dst=OUT/'early-onside-ground-pass/consequence-wording';dst.mkdir(parents=True,exist_ok=True)
    for stage in ('development','confirmation'):
        pairs=[(p,OUT/stage/'referee'/('medium-score-'+p.name)) for p in sorted((OUT/stage/'medium/score').glob('match-*.json'))]
        with ProcessPoolExecutor(max_workers=2) as pool:rows=[e for es in pool.map(one,pairs) for e in es]
        groups={a:Counter(r['observed'] for r in rows if r['key']==a) for a in POWER}
        save(dst/(stage+'-actual-targets.json'),dict(counts=groups,events=rows));print(stage,groups,flush=True)
if __name__=='__main__':main()
