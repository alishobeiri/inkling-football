"""Render the earliest scoring divergence after a progressive outlet that converted a draw into a win."""
from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from play_counterattack_assignment import INITIAL
from play_crowded_warning import read
from play_one_progressive_regain import OUT
from render_receiver_place_decision import render_pair


def main():
    pairs=read(OUT/'screen.json')['pairs']
    examples=[]
    for pair in pairs:
        old,new=pair['current'],pair['challenger']
        t=pair['first']
        if t is None or old[0]!=old[1] or new[0]<=new[1]:
            continue
        p=next(OUT.glob(f"screen-*/challenger/match-{pair['seed']}.json"))
        q=INITIAL/p.parent.parent.name/'current'/p.name
        games=[load_match(f) for f in (q,p)]
        a,b=[g['decisions'] for g in games]
        goal=next((i for i in range(t+1,min(t+151,len(a))) if b[i]['state']['score'][0]>a[i]['state']['score'][0]),None)
        if goal is not None:
            examples.append((goal-t,pair['seed'],q,p,t,goal))
    if not examples:
        return
    _,seed,q,p,t,goal=min(examples)
    games=[load_match(f) for f in (q,p)]
    for path in (q,p):
        assert any(r['seed']==seed and r['verified_decisions']==3001 for r in read(path.parent/'verified-decisions.json'))
    limit=min(goal-t+9,3000-t)
    arms={}
    for name,g in zip(('original','outlet'),games):
        rows=g['decisions'][t:t+limit+1]
        arms[name]=dict(buttons=''.join(r['reply'] for r in rows),
                        checks={str(age):state_hash(r['state']) for age,r in enumerate(rows)})
    tag=games[1]['decisions'][t]['first_progressive_regain']
    headline=f"Level score. Should @ play the ground pass toward #{tag['receiver']}?"
    dest=OUT/'one-pass-from-a-draw-to-a-win.mp4'
    render_pair(q,dict(seed=seed,tick=t,arms=arms),('original','outlet'),
                ('Current player','With the progressive pass option'),dest,headline=headline,
                mark_decision=True,post_ticks=limit,decision_label='FIRST DIFFERENT BUTTON')
    save(OUT/'one-pass-from-a-draw-to-a-win.json',dict(seed=seed,tick=t,goal=goal,
         score_when_offered=games[0]['decisions'][t]['state']['score'],first_buttons=[arm['buttons'][0] for arm in arms.values()],
         receiver=tag['receiver'],full_time=[g['score'] for g in games],video=dest.name,
         selection='Shortest time to an extra goal within fifteen seconds among paired fixtures where the current player drew and the pass-option player won.'))


if __name__=='__main__':
    main()
