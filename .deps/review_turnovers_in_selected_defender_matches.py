"""Compare first concessions and uncovered turnovers in the actual paired hard-match trajectories."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import sleep

from audit_clean_sheet_entries import entries, opening
from first_defender_at_loss import turnover
from match_store import load_match,save
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT as STUDY

OUT=STUDY/'review-of-first-goals'


def inspect(path):
    return inspect_game(load_match(path))


def inspect_game(g):
    rows=g['decisions']+[dict(state=g['final_state'])]
    first=next((t for t,r in enumerate(rows) if r['state']['score'][1]>0),None)
    result=dict(seed=g['seed'],score=g['score'],first_goal=first)
    if first is None:
        return result
    # Last normal-play opponent attack, allowing a momentary touch by our side.
    start=first-1
    own=0
    for t in range(first-1,-1,-1):
        s=rows[t]['state']
        if s['mode']!='normal' or s['score']!=rows[first-1]['state']['score']:
            break
        own=own+1 if s['possession'][0]==0 else 0
        if own==5:
            break
        start=t
    losses=[]
    for t in range(max(1,start-1),first):
        if f:=turnover(rows,t):
            bounds=[]
            if f['width']>=19:bounds.append('wide')
            if f['depth']>=36:bounds.append('upfield')
            if f['gap']>=5:bounds.append('defender farther than 5 m')
            r=rows[t]
            tag=r.get('first_defender_at_loss',{})
            losses.append(dict(tick=t,seconds_to_goal=(first-t)/10,**f,missed=bounds,shown=bool(tag),
                               actual=r['reply'],changed=bool(tag and r['reply']!=tag['original'])))
    central=next((t for t in entries(rows) if start<=t<first),None)
    result.update(start=start,entry=opening(rows,central) if central is not None else None,losses=losses)
    return result


def summarize(rs):
    ga=[r for r in rs if r['first_goal'] is not None]
    losses=[v for r in ga for v in r['losses']]
    return dict(games=len(rs),first_concessions=len(ga),goals_against=sum(r['score'][1] for r in rs),
                first_entry=Counter(r['entry']['kind'] if r['entry'] else 'no controlled central entry' for r in ga),
                after_home_turnover=sum(bool(r['losses']) for r in ga),
                after_eligible_home_turnover=sum(any(not v['missed'] for v in r['losses']) for r in ga),
                after_displayed_cue=sum(any(v['shown'] for v in r['losses']) for r in ga),
                bounds_on_home_losses=Counter(' + '.join(v['missed']) or 'inside bounds' for v in losses))


def main():
    OUT.mkdir(exist_ok=True)
    summary={};everything={'current':[],'challenger':[]}
    for group in ('screen','confirmation'):
        # Compute the trajectory descriptions from finished match files. Publish only after native verification.
        for arm in ('current','challenger'):
            paths=sorted(STUDY.glob(f'{group}-*/{arm}/match-*.json'))
            assert len(paths)==40
            with ProcessPoolExecutor(2) as pool:
                rs=list(pool.map(inspect,paths))
            summary.setdefault(group,{})[arm]=summarize(rs)
            everything[arm]+=rs
            for j,block in enumerate(read(STUDY/'design.json')[group],1):
                proof=STUDY/f'{group}-{j}'/arm/'verified-decisions.json'
                while not proof.exists():
                    sleep(10)
                assert sorted(r['seed'] for r in read(proof) if r['verified_decisions']==3001)==block
            save(OUT/(group+'-'+arm+'.json'),rs)
        print(group,summary[group],flush=True)
    summary['pooled']={k:summarize(rs) for k,rs in everything.items()}
    save(OUT/'results.json',summary)
    print('Pooled',summary['pooled'],flush=True)


if __name__=='__main__':
    main()
