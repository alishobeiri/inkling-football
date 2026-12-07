"""Compare what happens after the first different action in an otherwise identical full match."""
from collections import Counter
from math import dist
from pathlib import Path
from compare_possession_routes import OUT,SEEDS
from match_store import load_match,save
from measure_possession_routes import route_reader
from tactical_context import xy
import sys

def consequence(g,i):
    rs=g['decisions']+[dict(state=g['final_state'])]
    start=rs[i]['state'];loss=None;stoppage=None;receipt=None;gf=ga=0
    last=rs[min(i+50,len(rs)-1)]['state']
    for j in range(i+1,min(i+51,len(rs))):
        z=rs[j]['state']
        if z['score']!=start['score'] or z['mode']!='normal':
            stoppage=j-i
            break
        if z['possession'][0]==1:
            loss=j-i
            break
        if z['possession'][0]==0 and z['possession'][1]!=start['active'] and receipt is None:
            dx=(z['ball'][0]-start['ball'][0])*54.4
            receipt=dict(after=j-i,shirt=z['possession'][1],backward=dx< -3,progress=round(dx,1))
    return dict(loss=loss,stoppage=stoppage,teammate=receipt,
                control5=bool(i+50<len(rs) and loss is None and stoppage is None and last['possession'][0]==0),
                gf=last['score'][0]-start['score'][0],ga=last['score'][1]-start['score'][1])

def main(stage):
    result={}
    for level in ('hard','medium'):
        result[level]={}
        groups=OUT/stage/level
        for chal in sorted(d for d in groups.iterdir() if d.name!='usual'):
            total={k:Counter() for k in ('usual',chal.name)};cases=[]
            for seed in SEEDS[stage][level]:
                a,b=[d/f'match-{seed}.json' for d in (groups/'usual',chal)]
                if not(a.exists() and b.exists()):continue
                left,right=load_match(a),load_match(b)
                for i,(r,q) in enumerate(zip(left['decisions'],right['decisions'])):
                    assert r['state']==q['state']
                    if r['reply']==q['reply']:continue
                    info=route_reader(right)(right,i)
                    assert info is not None
                    selected=info[3].get(q['reply'],'other displayed action')
                    arms={k:consequence(g,i) for k,g in (('usual',left),(chal.name,right))}
                    cases.append(dict(seed=seed,tick=i,kind=selected,old=r['reply'],new=q['reply'],arms=arms))
                    for k,v in arms.items():
                        total[k].update(n=1,loss=v['loss'] is not None,control5=v['control5'],pass_to_teammate=v['teammate'] is not None,
                                        backward_receipt=bool(v['teammate'] and v['teammate']['backward']),gf=v['gf'],ga=v['ga'])
                    break
            if cases:
                result[level][chal.name]=dict(totals=total,cases=cases)
                print(level,chal.name,total,flush=True)
    save(OUT/(stage+'-first-divergence.json'),result)

if __name__=='__main__':main(sys.argv[1])
