"""Measure the next defensive phase after each referee-confirmed attacking offside."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
from compare_leading_offsides import OUT as BASE
from compare_early_onside import OUT as EARLY
from match_store import load_match,save
from offside_attempt import initial_request
from tactical_context import xy
from onside_passing import POWER

def aftermath(rs,start,initial_score):
    live=None;result='ten_seconds';controlled=0;defthird=False;box=False
    for j in range(start,len(rs)):
        s=rs[j]['state']
        if s['score']!=initial_score:
            result='their_goal' if s['score'][1]>initial_score[1] else 'our_goal';break
        if live is None:
            if s['mode']=='free_kick':continue
            live=j
        if j-live>=100:break
        if s['mode']!='normal':result='other_stoppage';break
        side,_=s['possession']
        if side==0:result='regained';break
        if side==1:
            controlled+=1
            defthird|=s['ball'][0]<-1/3
            box|=s['ball'][0]*54.4< -37.9 and abs(s['ball'][1]*83.6)<20.16
    else:result='full_time'
    return dict(result=result,ticks=min(100,j-live) if live is not None else 0,their_controlled_ticks=controlled,their_control_in_our_third=defthird,
                their_control_in_our_box=box,regained_within_three_seconds=result=='regained' and j-live<=30)
def one(args):
    p,ref=args;g=load_match(p);rs=g['decisions']+[dict(state=g['final_state'])]
    ws=[e['decision'] for e in json.loads(ref.read_text())['offsides'] if e['awarded_to']==1]
    candidates=[]
    for i,r in enumerate(rs[:-1]):
        if r['reply'] not in POWER or not initial_request(rs,i):continue
        s=r['state']
        for t in range(i+1,min(len(rs),i+56)):
            z=rs[t]['state'];a,n=z['possession']
            if z['score']!=s['score'] or z['mode']!='normal':break
            if a==1:candidates.append(t);break
            if a==0 and n!=s['active'] or rs[t].get('reply') in (*POWER,'s') and initial_request(rs,t):break
    candidates=set(candidates);out=[]
    for i in ws:
        s=rs[i+1]['state'];score=s['score']
        record=dict(seed=g['seed'],tick=i,offside=aftermath(rs,i+1,score))
        def location(t):return 54.4*dist(xy(s['ball']),xy(rs[t]['state']['ball']))
        near=[t for t in candidates if location(t)<=12 and abs(t-i)>=100 and (rs[t]['state']['score'][0]>rs[t]['state']['score'][1])==(score[0]>score[1])]
        if near:
            t=min(near,key=lambda u:(location(u),abs(u-i)));candidates.remove(t)
            record.update(other_tick=t,loss_distance_m=round(location(t),2),interception=aftermath(rs,t,rs[t]['state']['score']))
        out.append(record)
    return out
def summarize(a):
    return dict(events=len(a),results=Counter(r['result'] for r in a),regained_by_3s=sum(r['regained_within_three_seconds'] for r in a),opponent_reached_our_third=sum(r['their_control_in_our_third'] for r in a),opponent_reached_our_box=sum(r['their_control_in_our_box'] for r in a),
        opponent_controlled_seconds=sum(r['their_controlled_ticks'] for r in a)/10)
def run():
    pairs=[]
    for root,m in [(BASE/'development','score'),(BASE/'confirmation','score'),(EARLY/'development','usual')]:
        for p in sorted((root/'medium'/m).glob('match-*.json')):
            pairs.append((p,root/'referee'/('medium-'+m+'-'+p.name)))
    assert len({p.name for p,_ in pairs})==len(pairs)==60
    assert len({(p.parent/'features.json').read_bytes() for p,_ in pairs})==1
    with ProcessPoolExecutor(max_workers=2) as pool:rs=[e for v in pool.map(one,pairs) for e in v]
    pair=[e for e in rs if 'interception' in e]
    counts=dict(all_offsides=summarize([e['offside'] for e in rs]),**{k:summarize([e[k] for e in pair]) for k in ('offside','interception')})
    save(EARLY/'cost-of-attacking-offsides.json',dict(method="All actual attacking offside whistles in 60 distinct full medium fixtures of the same incumbent. From the first live tick after the restart, track up to ten simulated seconds, stopping at our first control, any new restart, a score change or full time. For a descriptive comparison only, pair each whistle without replacement with an intercepted pass in the same game, same leading/nonleading state, within 12 metres and at least 10 seconds away. No causal interpretation of the unmatched state differences.",counts=counts,events=rs));print(counts,flush=True)
if __name__=='__main__':run()
