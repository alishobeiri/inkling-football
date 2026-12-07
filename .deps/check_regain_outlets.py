"""Check whether the short first touch is supported by an open, onside receiver along the current heading."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
from compare_clean_defenses import frozen_json
from compare_leading_offsides import OUT as BASE
from probe_regain_balance import OUT
from match_store import load_match,save
from moving_offside import projection
from onside_passing import margin,POWER
from passing_targets import held_key,receivers,receiver_on_heading
from recovery_likelihood import secure_probability
from tactical_context import xy,lane_gap

def opportunity(rs,i,f,model):
    s=rs[i]['state'];h=held_key(s)
    if not h:return
    pitch=receivers(s,rs[i-1]['state']);n,x,y=receiver_on_heading(*pitch,h,POWER['p']);q=(x,y)
    if not n:return
    ops=[xy(p) for p,on in zip(s['theirs'],s['theirs_active']) if on]
    return dict(length=54.4*dist(pitch[:2],q),room=min(dist(q,o) for o in ops)*54.4,
                lane=lane_gap(pitch[:2],q,ops)*54.4,margin=max(margin(s,n),projection(s,n,5)),p=secure_probability(s,f,model))
def one(args):
    group,path=args
    model=json.loads((OUT/'forecasts/predictor.json').read_text())['model']
    data=json.loads(path.read_text())['records'];g=load_match(BASE/group/'medium/score'/path.name.replace('seed-','match-'));rs=g['decisions']
    for r in data:r['outlet']=opportunity(rs,r['tick'],r['situation'],model)
    return data
def condition(f,arm):
    if f is None:return False
    a=(4<f['length']<=27 and f['room']>=3 and f['lane']>=1.5 and f['margin']<=-.75)
    return a and (arm=='open' or (arm=='secure' and f['p']>=.60) or (arm=='fragile' and f['p']<.60))
def evalrows(data,arm):
    eligible=[r for r in data if condition(r['outlet'],arm)];sums={}
    for k in ('usual','short'):
        c=Counter()
        for r in eligible:
            o=r['outcomes'][k]
            for m in ('gf','ga','advanced','completed','kept_two','retained'):c[m]+=o[m]
        sums[k]=c
    a,b=sums['short'],sums['usual'];diff={k:a[k]-b[k] for k in ('gf','ga','advanced','completed','kept_two','retained')}
    altered=[r for r in eligible if r['outcomes']['usual']['button']!='p']
    passed=len(altered)>=12 and len({r['seed'] for r in altered})>=6 and diff['ga']<=0 and diff['gf']>=0 and diff['kept_two']>=0 and diff['advanced']>=0 and (diff['ga']<0 or diff['kept_two']>=3)
    return dict(eligible=len(eligible),changes=len(altered),usual=b,short=a,delta=diff,passed=passed)
def main():
    frozen_json(OUT/'outlet-design.json',dict(rules=['open','secure','fragile'],description="Following up on the failed blanket pass intervention, choose a short pass only when its likely nonkeeper receiver on the current heading is onside now and five ticks ahead, 4–27 metres away, with at least 3 metres of room and a 1.5-metre unobstructed lane. Check all such outlets and separately those with greater or less than 60 percent estimated chance of controlling the recovery. Select on development before checking confirmation. Require at least twelve changed buttons in six games, no worse goals, two-second retention and advances, plus fewer concessions or three more retained possessions. A successful condition needs a new set of seeds in addition to these previously used games."))
    selected=None
    for group in ('development','confirmation'):
        if group=='confirmation' and selected is None:break
        pairs=[(group,p) for p in sorted((OUT/group).glob('seed-*.json'))]
        with ProcessPoolExecutor(max_workers=2) as pool:data=[r for v in pool.map(one,pairs) for r in v]
        arms=['open','secure','fragile'] if group=='development' else [selected]
        res={a:evalrows(data,a) for a in arms}
        selected=max((a for a in arms if res[a]['passed']),key=lambda a:(-res[a]['delta']['ga'],res[a]['delta']['gf'],res[a]['delta']['kept_two']),default=None)
        save(OUT/('outlet-'+group+'.json'),dict(selected=selected,results=res));print(group,selected,res,flush=True)
if __name__=='__main__':main()
