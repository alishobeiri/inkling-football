"""Compare a winger's current run with turning toward an onside central receiver."""
from math import dist

from central_runner_cross import targets
from offside_attempt import initial_request
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from short_pass_projection import UNIT
from shot_preparation import metres


def turn_offer(rows,tick,ordinary):
    s=rows[tick]['state']
    n=s['active']
    if tick%4 or tick<2 or not n or s['score'][1] or s['mode']!='normal' or s['possession']!=[0,n]:
        return
    if ordinary not in (*UNIT,'5','r','R') or not initial_request(rows,tick):
        return
    x,y=metres(s['ball'])
    if x<26 or abs(y)<12 or rows[tick-2]['state']['possession']!=[0,n] or targets(s):
        return
    rivals=[metres(p) for p,on in zip(s['theirs'],s['theirs_active']) if on]
    pressure=min(dist((x,y),r) for r in rivals)
    if pressure<3:
        return
    current=held_key(s)
    held=[k for k in s['sticky'] if not current or k!=KEY_TO_ACTION[current]]
    if ordinary in UNIT and targets(dict(s,sticky=[*held,KEY_TO_ACTION[ordinary]])):
        return
    candidates=[]
    for aim in (('7','8','9') if y>0 else ('1','2','3')):
        if aim in (ordinary,current):
            continue
        # Change only the heading supplied to the receiver estimate. No simulated movement
        # or completion is treated as observed; recheck both after the actual turn.
        hypothesized=targets(dict(s,sticky=[*held,KEY_TO_ACTION[aim]]))
        for kick,r in hypothesized.items():
            if r['depth']>20 or r['width']>14 or r['space']<2.2 or r['onside']<.8:
                continue
            quality=(min(8,r['space'])-.17*r['depth']-.24*r['width']
                     +.6*(kick=='p')+.1*min(6,r['onside']))
            candidates.append((quality,aim,kick,r))
    if not candidates:
        return
    _,aim,kick,runner=max(candidates,key=lambda c:c[0])
    tag=dict(original=ordinary,options=[ordinary,aim],aim=aim,kick=kick,runner=runner['shirt'],actor=n)
    order=sorted(tag['options'],reverse=bool((tick+n)%2))
    labels={ordinary:KEY_TO_ACTION[ordinary].replace('_',' '),
            aim:f"turn {KEY_TO_ACTION[aim].replace('_',' ')} toward #{runner['shirt']}"}
    if ordinary=='5':
        labels[ordinary]='continue current motion'
    head=KEY_TO_ACTION.get(current,'none').replace('_',' ')
    delivery='a short ground pass' if kick=='p' else 'a lofted cross'
    text=(f"@ #{n} on the wing, {54.4-x:.0f} m from their goal line and {abs(y):.0f} m wide. "
          f"Current heading {head}. Nearest opponent {pressure:.0f} m. "
          f"If you turn, {delivery} could find #{runner['shirt']} ({runner['role']}), "
          f"{runner['depth']:.0f} m from their goal line and {runner['width']:.0f} m wide. "
          f"Estimated onside buffer {runner['onside']:.1f} m, space at reception {runner['space']:.1f} m. "
          f"You still need to play the pass after turning. "+' | '.join(k+'='+labels[k] for k in order))
    return text,tag


def main():
    from collections import Counter
    from match_store import load_match,save
    from measure_first_defender_action_values import MATCHES,FRESH
    from play_crowded_warning import read
    from test_central_runner_from_the_wing import OUT
    report={}
    for group,blocks in read(OUT/'design.json')['groups'].items():
        counts=Counter()
        for i,seeds in enumerate(blocks,1):
            folder=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
            for seed in seeds:
                rows=load_match(folder/f'match-{seed}.json')['decisions']
                end=-1
                found=False
                for t in range(0,len(rows)-80,4):
                    if t>=end and turn_offer(rows,t,rows[t]['reply']):
                        found=True
                        counts['opportunities']+=1
                        end=t+80
                counts['games_with_opportunity']+=found
        report[group]=dict(counts)
    save(OUT/'turning-opportunities.json',report)
    print(report)


if __name__=='__main__':
    main()
