"""Find the disposition of additional conceded goals in fresh games with changed outcomes."""
from concurrent.futures import ProcessPoolExecutor
import json,sys
from compare_situational_long import OUT,SEEDS
from match_store import load_match,save
from review_loft_concessions import origin

def one(args):
    stage,seed=args;root=OUT/stage/'medium';gs={m:load_match(root/m/f'match-{seed}.json') for m in ('usual','support')};rs={m:g['decisions']+[dict(state=g['final_state'])] for m,g in gs.items()}
    a,b=(g['score'] for g in gs.values())
    if a[1]==b[1]:return None
    i=next(t for t,(x,y) in enumerate(zip(rs['usual'][:-1],rs['support'][:-1])) if x['reply']!=y['reply'])
    assert rs['usual'][i]['state']==rs['support'][i]['state']
    data={}
    for m in gs:
        rows=rs[m];goals=[]
        for t in range(i+1,len(rows)):
            if rows[t]['state']['score'][1]<=rows[t-1]['state']['score'][1]:continue
            o=origin(rows,t);goals.append(dict(tick=t,ticks_from_choice=t-i,score=rows[t]['state']['score'],origin=o['kind'],origin_tick=o['tick']))
        data[m]=dict(score=gs[m]['score'],first_choice=rows[i]['reply'],goals_after_first_change=goals)
    return dict(seed=seed,first_change=i,starting_score=rs['usual'][i]['state']['score'],arms=data)
def main(stage):
    with ProcessPoolExecutor(max_workers=2) as pool:rs=[e for e in pool.map(one,[(stage,n) for n in SEEDS[stage]]) if e]
    save(OUT/stage/'changed-concessions.json',dict(method="All medium fixtures where the two policies conceded different totals. Replays share native observations up to the first different action. Later goals can follow a much longer, diverged sequence; elapsed ticks do not imply direct causation.",fixtures=rs))
    print(rs,flush=True)
if __name__=='__main__':main(sys.argv[1])
