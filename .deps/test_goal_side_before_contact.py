"""Let Inkling choose its approach before a close defensive duel, then replay both choices."""
from collections import Counter
from math import dist
from pathlib import Path
import sys

from compare_clean_defenses import frozen_json
from counterattack_assignment import blocking_point
from defensive_switch import SWITCH_RULES
from fit_counterattack_exposure import OUT as STUDY
from match_store import save
from phase_controls import keys_for
from player_context import KEY_TO_ACTION
from probe_incoming_receiver_policy import engine
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from study_second_defender import files
from tactical_context import direction
from test_counterattack_outlet_context import run_phase

OUT=STUDY/'goal-side-before-contact'
SYSTEM=('You control @. Our goal is to the left. You are the nearest defender. Decide whether to challenge '
        'immediately or take one step toward the goal-side shoulder before challenging. '
        'If a tackle only knocks the ball loose, consider which player will get the second touch. '
        + SWITCH_RULES + MENU_SUFFIX)
BUTTONS=keys_for(True,True,True)


def offer(rows,t,original,config):
    s=rows[t]['state'];side,rival=s['possession'];n=s['active']
    if side!=1 or rival<=0 or n<=0 or s['mode']!='normal' or not -.96<s['ball'][0]<-.03 or s['ball'][2]>1.1:
        return
    me=metres(s['ours'][n]);ball=metres(s['ball'])
    if not 1.2 <= dist(me,ball) <= 6 or me[0]<ball[0]-.6:
        return
    near=min((dist(metres(p),ball),j) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if on and j and j!=n)
    if near[0]+.1<dist(me,ball):
        return
    touch=projected(s,'theirs',rival,3);aim=direction(blocking_point(touch,2.1),me)
    direct=direction(touch,me)
    if aim==original or aim==direct or aim=='5':
        return
    labels={original:BUTTONS[original].replace('_',' '),aim:KEY_TO_ACTION[aim].replace('_',' ')+', approach from the goal side'}
    keys=list(labels)
    if (n+s['steps_left'])%2:keys=keys[::-1]
    text=(f"Their #{rival} controls the ball {54.4+ball[0]:.0f} m from our goal line. @ #{n} is "
          f"{dist(me,ball):.1f} m away, {me[0]-ball[0]:+.1f} m upfield of the ball. Our next defender "
          f"#{near[1]} is {near[0]:.1f} m away. "+' | '.join(k+'='+labels[k] for k in keys))
    return text,dict(original=original,alternative=aim,options=keys,actor=n,rival=rival)


def main():
    OUT.mkdir(exist_ok=True)
    stages={k:sorted({p.parent for p in v}) for k,v in files().items() if k in ('validation','confirmation')}
    frozen_json(OUT/'design.json',dict(system=SYSTEM,stages={k:[str(x) for x in v] for k,v in stages.items()},
        method='Select at most three nonoverlapping live openings per hard fixture. Require an opponent ball carrier in our half and a nearest outfield controlled defender 1.2–6 m away, level with or upfield of the ball. Compare the ordinary button with one step toward a point 2.1 m goal-side of the projected touch when that direction differs from running straight to the ball. Inkling selects the button, both policies react independently for fifteen seconds. Require at least ten changes, fewer goals conceded, no lower goal difference and no fewer recoveries in both disjoint groups before any full-match comparison.'))
    results={}
    for name,folders in stages.items():
        rs=run_phase(name,folders,__file__,OUT)
        totals={}
        for arm in ('current','read'):
            counts=Counter()
            for r in rs:
                a=r['arms'][arm]
                counts.update(gf=a['gf'],ga=a['ga'],regained=a['regained'],box=a['box'])
            totals[arm]=counts
        a,b=totals.values();changed=sum(r['chosen']!=r['tag']['original'] for r in rs)
        ok=changed>=10 and b['ga']<a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga'] and b['regained']>=a['regained']
        results[name]=dict(positions=len(rs),changed=changed,totals=totals,qualified=ok)
        save(OUT/(name+'.json'),results[name])
        print(name,results[name],flush=True)
        if not ok:break
    save(OUT/'decision.json',dict(qualified=len(results)==2 and all(r['qualified'] for r in results.values()),groups=results))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,system_prompt=SYSTEM,offer_fn=offer,
               model_path=STUDY/'model.json',observe_counter=True,before_first_concession=False)
    else:
        main()
