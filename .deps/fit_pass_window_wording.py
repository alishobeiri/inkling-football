"""Compare pass-timing language across both action orders and hold out another set of games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json,sys
from dotenv import load_dotenv
from math import dist
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_early_onside import OUT as EARLY
from compare_leading_offsides import OUT as PARENT
from early_onside_pass import CARRY,window
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from offside_attempt import initial_request
from moving_offside import projection
from onside_passing import margin,POWER
from passing_targets import held_key,receivers,receiver_on_heading
from phase_controls import prompt_keys
from sampling_protocol import menu_orders
from tactical_context import xy,lane_gap
from pass_window_wording import build
OUT=EARLY/'consequence-wording'
MODES=('consequence','examples','preference')
def reserve_positions(path):
    game=load_match(path);rs=game['decisions'];out=[]
    for i,r in enumerate(rs):
        k=r['reply'];s=r['state']
        if i<1 or k not in CARRY or r.get('proposed_reply') or not s['active'] or s['ball'][0]>.74 or not initial_request(rs,i):continue
        h=held_key(s)
        if h not in ('6','3','9'):continue
        f=window(rs,i)
        if f:n=f['target'];m=f['contact'];tag='open'
        else:
            pitch=receivers(s,rs[i-1]['state']);n,x,y=receiver_on_heading(*pitch,h,POWER['p'])
            if not n or x-pitch[0]<.075 or s['ours'][n][0]<=0 or not 5<=dist(pitch[:2],(x,y))*54.4<=29:continue
            m=projection(s,n,8)
            if margin(s,n)<1 or m<1 or projection(s,n,18)<.2:continue
            ops=[xy(p) for p,on in zip(s['theirs'],s['theirs_active']) if on]
            if min(dist(o,(x,y)) for o in ops)*54.4<2.3 or lane_gap(pitch[:2],(x,y),ops)*54.4<1.45:continue
            tag='beyond'
        same=[a for a in out if a['group']==tag]
        if len(same)>=2 or any(abs(r['frame']-a['tick'])<50 for a in same):continue
        out.append(dict(seed=game['seed'],tick=i,group=tag,k=k,shirt=n,margin=m))
    return out
def run(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(profiles=list(MODES),rule="In the 20 development games evaluate each wording on every recorded early-pass opening and the preset sample of beyond-the-line runners. Require at least 80 percent of both kinds of reads to choose the legal alternative in BOTH menu orders. Rank by weaker class then overall accuracy; break ties in favour of consequence over examples over explicit preference. Freeze one wording, then apply unchanged on up to two nonoverlapping windows per class per seed from a disjoint set of 20 medium games. Distinguish choosing a safe projected pass from the referee deciding an actual offence."))
    if stage=='development':
        rows=json.loads((EARLY/'development/order-and-state-check.json').read_text())['events'];modes=MODES
    else:
        selected=json.loads((OUT/'development.json').read_text())['selected']
        if selected is None:return
        paths=sorted((PARENT/'confirmation/medium/score').glob('match-*.json'))
        with ProcessPoolExecutor(max_workers=2) as pool:rows=[r for items in pool.map(reserve_positions,paths) for r in items]
        modes=(selected,)
    load_dotenv(ROOT/'.env');db=DecisionCache(CACHE,'',(EARLY/'development/medium/early/sampler-checkpoint.txt').read_text().strip())
    def query(args):
        mode,r=args;sy,st=build(mode,r);opts=sorted(menu_orders(st,prompt_keys(sy)),key=lambda a:a.index('p='))
        expected='p' if r['group']=='open' else r['k']
        decision=[db.choose(t,sy) for t in opts]
        return dict(mode=mode,seed=r['seed'],tick=r['tick'],group=r['group'],expected=expected,choices=decision,both=all(k==expected for k in decision))
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(query,[(m,r) for m in modes for r in rows]))
    finally:db.db.close()
    reports={};eligible=[]
    for m in modes:
        byclass={}
        for t in ('open','beyond'):
            z=[r for r in results if r['mode']==m and r['group']==t]
            byclass[t]=dict(n=len(z),both_correct=sum(a['both'] for a in z),rate=sum(a['both'] for a in z)/max(1,len(z)))
        reports[m]=byclass
        if all(c['n']>=8 and c['rate']>=.8 for c in byclass.values()):eligible.append(m)
    selected=max(eligible,key=lambda m:(min(c['rate'] for c in reports[m].values()),sum(c['both_correct'] for c in reports[m].values()),-MODES.index(m)),default=None)
    save(OUT/(stage+'.json'),dict(selected=selected,results=reports,examples=results));print(stage,reports,selected,flush=True)
if __name__=='__main__':run(sys.argv[1])
