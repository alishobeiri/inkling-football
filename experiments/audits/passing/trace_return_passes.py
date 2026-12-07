"""Check which player actually receives each deliberate short return pass and where the ball goes."""
from collections import Counter
from pathlib import Path
from math import dist,hypot
import sys
from compare_possession_routes import OUT
from match_store import load_match,save
from possession_routes import recycled
from measure_possession_routes import route_reader
from tactical_context import xy
from passing_targets import held_key

def events(g):
    rows=g['decisions']+[dict(state=g['final_state'])]
    last=-1
    read=route_reader(g)
    for i,r in enumerate(rows[:-1]):
        if i<=last or r['reply']!='p':continue
        cue=read(g,i)
        if not cue or cue[3].get('p')!='back_pass':continue
        s=r['state'];n=s['active']
        lookup=recycled(s,rows[i-1]['state'] if i else None,require_block=False)
        target=lookup['p'][2] if lookup and 'p' in lookup else None
        assert target is not None
        phase='unresolved';shirt=dx=flight=None;turned=False
        for j in range(i+1,min(i+41,len(rows))):
            z=rows[j]['state'];prev=rows[j-1]['state']
            if z['mode']!='normal' or z['score']!=s['score']:
                phase='stoppage';break
            if flight is None and prev['active']==n and prev['possession']==[0,n]:
                v=xy(z['ball_direction'])
                if hypot(*v)*54.4>.8 and dist(v,xy(prev['ball_direction']))*54.4>.55:
                    flight=j-i
                elif prev['possession']==[0,n] and held_key(prev)!=held_key(s):turned=True
            if z['possession'][0]==1:phase='lost';break
            if z['possession'][0]==0 and z['possession'][1]!=n:
                shirt=z['possession'][1];phase='teammate';dx=(z['ball'][0]-s['ball'][0])*54.4;break
        last=j-1
        yield dict(seed=g['seed'],i=i,x=s['ball'][0],target=target,phase=phase,shirt=shirt,dx=dx,
                   flight=flight,turned=turned,head=held_key(s))

def main(stage):
    allgroups={}
    for level in ('hard','medium'):
        for mode in ('recycle','combined','aim_through','single_turn'):
            d=OUT/stage/level/mode
            cs=[z for p in d.glob('match-*.json') for z in events(load_match(p))]
            summary={}
            for name,subset in (('all',cs),('own_half',[c for c in cs if c['x']<0]),('their_half',[c for c in cs if c['x']>=0])):
                counts=Counter()
                for c in subset:
                    counts.update(attempts=1,lost=c['phase']=='lost',teammate=c['phase']=='teammate',backward=c['dx'] is not None and c['dx']< -3,
                        named=c['shirt']==c['target'],changed_heading=c['turned'],launch_detected=c['flight'] is not None)
                summary[name]=counts
            allgroups[level+'-'+mode]=dict(summary=summary,cases=cs)
            print(level,mode,summary['all'],flush=True)
    save(OUT/(stage+'-return-passes.json'),allgroups)

if __name__=='__main__':main(sys.argv[1])
