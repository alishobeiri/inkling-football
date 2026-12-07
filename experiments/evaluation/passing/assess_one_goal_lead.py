"""Compare what happened after the same team first went one goal up in each paired game."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from match_store import load_match,save
from play_crowded_warning import read
from study_second_defender import OUT


def phases(game):
    rows=game['decisions']+[dict(state=game['final_state'])]
    opening=next((i for i,r in enumerate(rows) if r['state']['score'][0]-r['state']['score'][1]==1),None)
    if opening is None:
        return dict(first=None)
    before=rows[opening]['state']['score']
    next_score=next((r['state']['score'] for r in rows[opening+1:] if r['state']['score']!=before),None)
    lost_lead=any(r['state']['score'][0]<=r['state']['score'][1] for r in rows[opening+1:])
    score=game['score']
    for r in rows:
        if r.get('second_defender'):
            assert r['state']['score'][0]-r['state']['score'][1]==1
    return dict(first=opening,at_first=before,won=score[0]>score[1],clean=score[1]==0,level_again=lost_lead,
                extended_first=bool(next_score and next_score[0]>before[0]),
                equalized_first=bool(next_score and next_score[1]>before[1]),
                no_more_goals=next_score is None,goals_added=score[0]-before[0],conceded_after=score[1]-before[1])


def one(pair):
    originals,challenger=pair
    before,after=[load_match(p) for p in pair]
    a,b=phases(before),phases(after)
    assert a['first']==b['first'] and a.get('at_first')==b.get('at_first')
    cutoff=len(before['decisions']) if a['first'] is None else a['first']
    for x,y in zip(before['decisions'][:cutoff],after['decisions'][:cutoff],strict=True):
        assert x['state']==y['state'] and x['reply']==y['reply']
    return dict(seed=before['seed'],current=a,support=b)


def main():
    groups={}
    source=OUT/'narrow-lead-full-matches'
    plan=read(source/'design.json')
    groups['screen']=[(Path(plan['baseline_folders'][j])/p.name,p) for j in range(2)
                      for p in (source/f'screen-{j+1}'/'support').glob('match-*.json')]
    fresh=OUT/'narrow-lead-independent'
    for stage in ('first','confirmation'):
        if (fresh/(stage+'.json')).exists():
            groups[stage]=[(p.parent.parent/'current'/p.name,p) for p in fresh.glob(stage+'-*/support/match-*.json')]
    out={}
    for stage,pairs in groups.items():
        assert len(pairs)==40
        with ProcessPoolExecutor(3) as pool:
            rs=list(pool.map(one,pairs))
        totals={}
        for name in ('current','support'):
            cases=[r[name] for r in rs if r[name]['first'] is not None]
            totals[name]=dict(reached_same_lead=len(cases),**{k:sum(z[k] for z in cases) for k in
                        ('won','clean','level_again','extended_first','equalized_first','no_more_goals','goals_added','conceded_after')})
        out[stage]=dict(totals=totals,cases=rs)
        print(stage,totals,flush=True)
    save(OUT/'after-first-lead.json',out)


if __name__=='__main__':main()
