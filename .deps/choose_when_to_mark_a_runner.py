"""Test simple pre-pass marking triggers on already verified alternate same-state continuations."""
from collections import Counter
from math import dist

from compare_clean_defenses import frozen_json
from match_store import load_match, save
from play_crowded_warning import read
from replay_mark_before_or_after_release import ARMS, GROUPS, OUT as REPLAY
from short_pass_projection import projected
from shot_preparation import metres

OUT=REPLAY/'when-another-player-can-press'


def visible_conditions(s,alert):
    active=s['active'];target=projected(s,'theirs',alert['shirt'],5);ball=metres(s['ball'])
    me=metres(s['ours'][active]);others=[metres(p) for n,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if on and n not in (0,active)]
    other_to_ball=min(dist(p,ball) for p in others)
    other_to_target=min(dist(p,target) for p in others)
    return dict(teammate_can_press=other_to_ball<=7 and other_to_ball+1.5<dist(me,ball),
        closest_to_receiver=dist(me,target)<=other_to_target,
        runner_without_close_cover=other_to_target>6 and dist(me,target)<other_to_target,
        runner_closer_than_passer=dist(me,target)+2<dist(me,ball))


def rows(group,study,phase):
    results=[]
    for j,block in enumerate(read(study/'design.json')[phase],1):
        for seed in block:
            cases=read(REPLAY/group/f'seed-{seed}.json')['records']
            if not cases:
                continue
            g=load_match(study/f'{phase}-{j}'/'current'/f'match-{seed}.json')
            for rec in cases:
                s=g['decisions'][rec['tick']]['state']; assert s['active']==rec['alert']['actor']
                results.append((visible_conditions(s,rec['alert']),rec))
    return results


def evaluate(events,rule=None):
    total=Counter()
    for facts,r in events:
        take=rule is not None and facts[rule[0]]
        arm=r['arms'][rule[1] if take else 'usual'];v=arm['outcomes']
        total.update(positions=1,eligible=take,changed=arm['buttons']!=r['arms']['usual']['buttons'],
            gf=v['goals_for'],ga=v['goals_against'],regains=v['stable_regain_by_8s'],box=v['box_before_regain'])
    return total


def qualifies(a,b):
    return (b['changed']>=5 and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga'] and b['regains']>=a['regains']
            and b['box']<=a['box'] and (b['ga']<a['ga'] or b['regains']>a['regains']))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method=(
        'At the initial alert compare four fixed geometric conditions for showing an early marking prompt, '
        'waiting for confirmed flight, or allowing both. Otherwise stay with ordinary play. Evaluate only '
        'previously replayed branches under the same earlier Inkling player. Require five changed windows, '
        'no worse goals against, goal difference, regains or box entries, and improved regains or goals against '
        'in each of the first two groups. Lock one rule by conceded goals, regains and box entries before '
        'checking the third. The three aggregate group totals were known, so a candidate still needs fresh '
        'matched play by the current defender.')))
    groups={};baseline={};chosen=None;result={}
    for group,study,phase in GROUPS:
        events=rows(group,study,phase);groups[group]=events;baseline[group]=evaluate(events)
        if group=='replication':
            rules=[(field,arm) for field in events[0][0] for arm in ARMS if arm!='usual']
            eligible=[]
            for rule in rules:
                tested=[evaluate(events,rule) for events in groups.values()]
                if all(qualifies(baseline[g],m) for g,m in zip(groups,tested,strict=True)):
                    eligible.append(((-sum(m['ga'] for m in tested),sum(m['regains'] for m in tested),
                                      -sum(m['box'] for m in tested)),rule))
            chosen=max(eligible)[1] if eligible else None
            frozen_json(OUT/'chosen.json',dict(rule=list(chosen) if chosen else None))
        result={g:dict(usual=baseline[g],conditional=evaluate(e,chosen)) for g,e in groups.items()}
        save(OUT/'results.json',result)
        if group=='replication' and not chosen:
            break
    save(OUT/'decision.json',dict(rule=chosen,advance=bool(chosen and 'prospective' in result and
        qualifies(result['prospective']['usual'],result['prospective']['conditional'])),results=result))
    print('Rule',chosen,result,flush=True)


if __name__=='__main__':
    main()
