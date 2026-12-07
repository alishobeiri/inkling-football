"""Score the hosted defender's local pressure choices against the three measured native alternatives."""
from concurrent.futures import ThreadPoolExecutor
from math import dist

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from phase_controls import keys_for
from play_crowded_warning import read
from pressure_controls import PRESSURE_RULES
from probe_press_after_home_loss import OUT as BRANCHES, PLAYER, REPEAT, scores
from qualify_inkling import file_hash
from rank_pressure_with_cover import vector
from sampling_protocol import MENU_SUFFIX,displayed_keys

OUT=BRANCHES/'hosted-pressure-choices'
SYSTEM=('A central turnover in our half has put an opponent on the ball. Defend the left goal. '
        'Compare the usual button to a short press. Use a defender who can reach the next touch and '
        'keep cover for the inside run when possible. '+PRESSURE_RULES+' '+SWITCH_RULES+MENU_SUFFIX)


def menus(s,r,usual):
    f=r['info']
    x=vector(s,f)
    names=keys_for(True,True)
    intro=(f"Their #{f['carrier']} has just won the ball {f['depth']:.0f} m from our goal line. "
           f"@ #{f['active']} is {f['gap']:.1f} m from the carrier. Our #{f['helper']} is {f['helper_gap']:.1f} m away. ")
    choices=[(usual,'usual '+names[usual].replace('_',' ')),('c','press with @'),('b','ask a teammate to press')]
    rot=(r['tick']+f['active'])%3
    items=' | '.join(k+'='+v for k,v in choices[rot:]+choices[:rot])
    direction='goal-side of the ball' if x[4]>=0 else 'behind the carrier'
    gap=(f"A second defender covers the direct route {x[6]:.0f} m from its centre"
         if x[6]<10 else 'The nearest other goal-side cover is at least 10 m off the direct route, or absent')
    detail=(f"@ is {abs(x[4]):.1f} m {direction}, {x[5]:.1f} m to the side of the direct route. "
            f"{gap}. There are {int(x[7])} unmarked opponents ahead of the ball in the centre. ")
    a,b=intro+items,intro+detail+items
    assert list(displayed_keys(a,names))==list(displayed_keys(b,names))
    return a,b


def main():
    OUT.mkdir(exist_ok=True)
    config=read(PLAYER/'player/features.json')['passing_target_comparison']['hard_defense_rl']
    frozen_json(OUT/'design.json',dict(fixtures=read(BRANCHES/'design.json')['groups'],
        checkpoint_profile_sha256=file_hash(PLAYER/'player/features.json'),system=SYSTEM,
        method='Ask the same hosted hard-defense Inkling specialist to choose the ordinary action, personal '
        'Pressure or Team Pressure from each original central turnover. Both prompts use identical keys and '
        'order; the second describes lateral cover and unmarked runners. Look up the chosen button in native '
        'matched trials where a press was released at 0.6 s or on possession change. This comparison measures '
        'selection quality under those fixed follow-up controls, separately from later fully reacting play.'))
    cache=DecisionCache(CACHE,SYSTEM,config['sampler'])
    reports={}
    try:
        for group,study,stage,arm in [('screen',PLAYER,'screen','challenger'),
                ('confirmation',PLAYER,'confirmation','challenger'),('transfer',REPEAT,'screen','current')]:
            requests=[]
            for path in sorted(study.glob(f'{stage}-*/{arm}/match-*.json')):
                rs=read(BRANCHES/group/path.name)
                if not rs:
                    continue
                game=load_match(path)
                for r in rs:
                    row=game['decisions'][r['tick']]
                    requests.append((r,*menus(row['state'],r,row['reply']),row['reply']))
            def choose(q):
                r,a,b,usual=q
                keys={k:cache.choose(text,SYSTEM) for k,text in [('plain',a),('shape',b)]}
                assert all(k in ('b','c',usual) for k in keys.values())
                arms={name:{'c':'personal','b':'teammate'}.get(key,'usual') for name,key in keys.items()}
                return dict(seed=r['seed'],tick=r['tick'],usual=usual,buttons=keys,selected=arms,
                            arms={'usual':r['arms']['usual'],**{m:r['arms'][k] for m,k in arms.items()}})
            with ThreadPoolExecutor(4) as pool:
                rows=list(pool.map(choose,requests))
            result={}
            for name in ('usual','plain','shape'):
                result[name]=dict(scores(rows,name))
                if name!='usual':
                    result[name].update(personal=sum(r['buttons'][name]=='c' for r in rows),
                        team=sum(r['buttons'][name]=='b' for r in rows))
            reports[group]=dict(n=len(rows),different_with_cover=sum(r['buttons']['plain']!=r['buttons']['shape'] for r in rows),
                                arms=result)
            save(OUT/(group+'.json'),rows)
            save(OUT/'results.json',reports)
            print(group,reports[group],flush=True)
    finally:
        cache.db.close()


if __name__=='__main__':
    main()
