"""Find the physical action preceding own-half turnovers on the current two-order Hard trajectories."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist

from compare_clean_defenses import frozen_json
from first_defender_at_loss import turnover
from match_store import load_match,save
from play_crowded_warning import read
from qualify_unranked_defender_options import OUT as STUDY
from review_turnovers_in_selected_defender_matches import inspect_game
from shot_preparation import metres
from trace_native_concessions import scan

OUT=STUDY/'physical-possession-losses-before-the-first-goal'
PASS={'short pass','long pass','high pass'}


def preceding_owner(rows,last):
    state=rows[last]['state']
    shirt=state['possession'][1]
    start=last
    first_held=last
    loose=0
    controlled=1
    before=None
    for i in range(last-1,-1,-1):
        s=rows[i]['state']
        if s['mode']!='normal' or s['score']!=state['score']:
            break
        side,n=s['possession']
        if side==-1:
            loose+=1
            if loose>10:
                break
        elif (side,n)==(0,shirt):
            controlled+=1
            loose=0
            first_held=i
        else:
            before=[side,n]
            break
        start=i
    return start,first_held,controlled,before


def one(job):
    group,path=job
    dest=OUT/group/path.name
    if dest.exists():
        return read(dest)
    game=load_match(path)
    rows=game['decisions']
    attack=inspect_game(game)
    end=attack['first_goal'] or len(rows)
    last_goal_loss=attack['losses'][-1]['tick'] if attack.get('losses') else None
    events=[]
    physical=scan((path,OUT/group/'native-touches'))
    assert physical['score']==game['score']
    for t in range(1,min(end,len(rows))):
        info=turnover(rows,t)
        if not info:
            continue
        last,n=info['prev'],info['shirt_lost']
        start,owned,controls,before=preceding_owner(rows,last)
        s=rows[last]['state']
        # Physical contacts are stamped during the transition to the next observation.
        touches=[e for e in physical['touches'] if max(0,start-1)<=e['tick']<t]
        our=[e for e in touches if e['team']==0 and e['shirt']==n]
        contact=our[-1] if our else None
        kind=contact['action'] if contact else 'unobserved'
        if kind in PASS|{'shot','header'} and contact['type']=='kicked':
            mechanism=kind+' released'
        elif before and before[0]==1 and controls<=5:
            mechanism='short regain without a release'
        elif before and before[0]==0 and controls<=5:
            mechanism='short teammate receipt without a release'
        else:
            mechanism='other loss without a release' if contact else 'physical touch unobserved'
        x,y=metres(s['ball'])
        nearest=min(dist(metres(q),(x,y)) for q,on in zip(s['theirs'],s['theirs_active']) if on)
        event=dict(seed=game['seed'],turnover=t,last_control=last,first_control=owned,controlled_ticks=controls,
                   prior_owner=before,shirt=n,mechanism=mechanism,contact=contact,button=rows[last]['reply'],
                   inputs=''.join(r['reply'] for r in rows[owned:last+1]),depth=54.4+x,width=abs(y),
                   nearest_rival_m=nearest,last_loss_in_scoring_attack=(t==last_goal_loss))
        if t==last_goal_loss:
            event['seconds_to_goal']=(end-t)/10
        future=rows[t+80]['state'] if t+80<len(rows) else game['final_state']
        event['conceded_within_8s']=future['score'][1]>rows[t]['state']['score'][1] if t+80<=len(rows) else None
        events.append(event)
    assert sum(e['last_loss_in_scoring_attack'] for e in events)==int(last_goal_loss is not None)
    result=dict(seed=game['seed'],score=game['score'],events=events)
    save(dest,result)
    return result


def summarize(games):
    groups=defaultdict(Counter)
    for g in games:
        for e in g['events']:
            for k in ('all',e['mechanism'],'keeper' if e['shirt']==0 else 'outfield'):
                c=groups[k]
                c['turnovers']+=1
                c['last_loss_in_scoring_attack']+=e['last_loss_in_scoring_attack']
                if e['conceded_within_8s'] is not None:
                    c['complete_8s']+=1
                    c['conceded_within_8s']+=e['conceded_within_8s']
    return groups


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(STUDY/'design.json')
    frozen_json(OUT/'design.json',dict(groups={k:plan[k] for k in ('screen','confirmation')},method=(
        'On every candidate trajectory in the two verified forties, inspect native physical contacts for every '
        'live own-half loss satisfying the existing turnover detector before its first goal conceded. Classify '
        'the last observation of our player, the last actual touch by that player, duration of possession and '
        'whether they just won or received the ball. Count the final own-half loss in each scoring attack '
        'once, and provide all comparable turnovers as a denominator. A pass request alone is not a release.')))
    result={}
    all_games=[]
    for phase in ('screen','confirmation'):
        (OUT/phase/'native-touches').mkdir(parents=True,exist_ok=True)
        jobs=[]
        for i,block in enumerate(plan[phase],1):
            d=STUDY/f'{phase}-{i}'/'challenger'
            assert sorted(v['seed'] for v in read(d/'verified-decisions.json') if v['verified_decisions']==3001)==block
            jobs.extend((phase,d/f'match-{s}.json') for s in block)
        with ProcessPoolExecutor(2) as pool:
            games=list(pool.map(one,jobs))
        all_games.extend(games)
        result[phase]=summarize(games)
        save(OUT/'results.json',result)
        print(phase,result[phase]['all'],flush=True)
    result['pooled']=summarize(all_games)
    save(OUT/'results.json',result)


if __name__=='__main__':
    main()
