"""Find attempted passes to a teammate coming back onside and account for every outcome."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
from compare_leading_offsides import OUT as BASE
from match_store import load_match,save
from offside_attempt import initial_request
from moving_offside import projection
from onside_passing import margin,POWER
from passing_targets import held_key,receivers,receiver_on_heading
from tactical_context import xy,lane_gap

OUT=BASE/'runner-checking-back'
def situation(rows,i,k):
    if k not in POWER:return
    s=rows[i]['state'];n=s['active'];head=held_key(s)
    if not n or not head or not initial_request(rows,i):return
    pitch=receivers(s,rows[i-1]['state'] if i else None)
    shirt,x,y=receiver_on_heading(*pitch,head,POWER[k])
    if not shirt or s['ours'][shirt][0]<=0:return
    start=margin(s,shirt);near=projection(s,shirt,5);later=projection(s,shirt,15)
    if start<.35 or near<-.7 or later>-.4 or near-start>-.22 or later-near>-.4:return
    rivals=[xy(p) for p,on in zip(s['theirs'],s['theirs_active']) if on]
    pressure=min(dist(pitch[:2],p) for p in rivals)*54.4
    lane=lane_gap(pitch[:2],(x,y),rivals)*54.4
    if pressure<3.2 or lane<1.2:return
    return dict(shirt=shirt,head=head,button=k,start=start,soon=near,later=later,pressure=pressure,lane=lane)
def one(args):
    f,ref=args;g=load_match(f);rs=g['decisions']+[dict(state=g['final_state'])];events=[]
    calls={x['decision'] for x in json.loads(ref.read_text())['offsides'] if x['awarded_to']==1}
    for i,r in enumerate(rs[:-1]):
        a=situation(rs,i,r['reply'])
        if a is None:continue
        s=r['state'];outcome='unresolved';who=a['shirt'];n=s['active']
        for j in range(i+1,min(i+56,len(rs))):
            z=rs[j]['state'];side,m=z['possession']
            if j-1 in calls:outcome='offside';break
            if s['score']!=z['score'] or z['mode']!='normal':outcome='stoppage';break
            if side==1:outcome='intercepted';break
            if side==0 and m!=n:outcome='named receiver' if m==who else 'other teammate';break
        events.append(dict(seed=g['seed'],tick=i,observed=outcome,**a))
    return events
def main():
    OUT.mkdir(exist_ok=True)
    from fit_receiver_offside_risk import plan
    groups=plan()
    for stage in ['train','tune','test','development','confirmation']:
        if stage in groups:
            from pathlib import Path
            ps=[(Path(p),Path(r)) for p,r in groups[stage] if '/medium/' in p]
        else:
            ps=[(p,BASE/stage/'referee'/('medium-score-'+p.name)) for p in sorted((BASE/stage/'medium/score').glob('match-*.json'))]
        with ProcessPoolExecutor(max_workers=2) as pool:events=[v for vs in pool.map(one,ps) for v in vs]
        counts=Counter(e['observed'] for e in events)
        save(OUT/(stage+'.json'),dict(fixtures=len(ps),counts=counts,events=events));print(stage,len(ps),counts,flush=True)
if __name__=='__main__':main()
