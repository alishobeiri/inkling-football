"""Check whether Inkling reads projection of the offside line independently of button order."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from dotenv import load_dotenv
from compare_early_onside import OUT
from compare_dribble_pursuit import CACHE,ROOT
from early_onside_pass import CARRY,SYSTEM,cue,window
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from offside_attempt import initial_request
from moving_offside import projection
from onside_passing import margin,POWER
from passing_targets import held_key,receivers,receiver_on_heading
from player_context import KEY_TO_ACTION
from sampling_protocol import menu_orders,MENU_SUFFIX,BALANCED_SUFFIX
from phase_controls import prompt_keys
from tactical_context import xy,lane_gap
from math import dist

def examples():
    root=OUT/'development/medium/early';groups={'open':[],'beyond':[]}
    for p in sorted(root.glob('match-*.json')):
        g=load_match(p);rs=g['decisions'];seen=0
        for i,r in enumerate(rs):
            s=r['state'];read=r.get('early_reply')
            if read:
                f=window(rs,i);groups['open'].append(dict(seed=g['seed'],tick=i,k=read,shirt=f['target'],margin=f['contact'],further=f['later'],actual=r['reply'],live=cue(g,i,read)))
            if not i or seen>=2 or r.get('proposed_reply') or r['reply'] not in CARRY or s['ball'][0]>.74 or not s['active'] or not initial_request(rs,i):continue
            head=held_key(s)
            if head not in ('6','9','3'):continue
            pitch=receivers(s,rs[i-1]['state']);shirt,x,y=receiver_on_heading(*pitch,head,POWER['p'])
            if not shirt or s['ours'][shirt][0]<=0 or x-pitch[0]<.075 or not 5<=dist(pitch[:2],(x,y))*54.4<=29:continue
            rivals=[xy(o) for o,on in zip(s['theirs'],s['theirs_active']) if on]
            if min(dist((x,y),v)*54.4 for v in rivals)<2.3 or lane_gap(pitch[:2],(x,y),rivals)*54.4<1.45:continue
            now=margin(s,shirt);contact=projection(s,shirt,8);later=projection(s,shirt,18)
            if now<1 or contact<1 or later<.2:continue
            if any(xx['seed']==g['seed'] and abs(i-xx['tick'])<50 for xx in groups['beyond'][-2:]):continue
            groups['beyond'].append(dict(seed=g['seed'],tick=i,k=r['reply'],shirt=shirt,margin=contact,further=later));seen+=1
    return [dict(group=group,**r) for group,z in groups.items() for r in z]
def run():
    root=OUT/'development/medium/early';assert len(list(root.glob('match-*.json')))==20
    load_dotenv(ROOT/'.env');db=DecisionCache(CACHE,'',(root/'sampler-checkpoint.txt').read_text().strip())
    keys=prompt_keys(SYSTEM)
    def controls(r):
        k=r['k'];n=r['shirt']
        condition='onside at kick contact, then beyond the line one second later' if r['group']=='open' else 'beyond the offside line at kick contact and one second later'
        prompt=(f'You are facing #{n} in an open ground lane. The runner projects {condition}. '
                f'p=play a short ground pass toward #{n} | {k}=continue with '+KEY_TO_ACTION[k].replace('_',' '))
        first,second=sorted(menu_orders(prompt,keys),key=lambda m:m.index('p='))
        a=db.choose(first,SYSTEM);b=db.choose(second,SYSTEM)
        out=dict(r,order_pass_first=a,order_carry_first=b,balanced=db.choose(first,SYSTEM.removesuffix(MENU_SUFFIX)+BALANCED_SUFFIX))
        if 'live' in r:
            other=next(t for t in menu_orders(r['live'],keys) if t!=r['live'])
            assert db.choose(r['live'],SYSTEM)==r['actual']
            out['live_reversed']=db.choose(other,SYSTEM)
        return out
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:events=list(pool.map(controls,examples()))
    finally:db.db.close()
    counts={}
    for group in ('open','beyond'):
        rs=[r for r in events if r['group']==group]
        counts[group]=dict(rows=len(rs),pass_first=sum(r['order_pass_first']=='p' for r in rs),carry_first=sum(r['order_carry_first']=='p' for r in rs),
                           balanced_pass=sum(r['balanced']=='p' for r in rs),order_agreement=sum(r['order_carry_first']==r['order_pass_first'] for r in rs))
        if group=='open':counts[group].update(live_pass=sum(r['actual']=='p' for r in rs),live_reversed_pass=sum(r['live_reversed']=='p' for r in rs))
    save(OUT/'development/order-and-state-check.json',dict(method="All early-window offers in the development games plus up to two distinct in-game positions per seed with a similarly open ground lane where the runner projects beyond the line now and at kick contact. Show the same two buttons in each order and with order-averaged single-token scores. These are prompt replays of real positions, never actions used in the full games.",counts=counts,events=events));print(counts,flush=True)
if __name__=='__main__':run()
