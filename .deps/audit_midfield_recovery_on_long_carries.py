"""Count early opportunities to defend a sustained central carry on the selected hard player."""
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from time import sleep

from central_carry_cover import starts
from compare_clean_defenses import frozen_json
from match_store import load_match, save
from measure_first_defender_action_values import MATCHES, FRESH
from long_carry_screen import openings
from play_crowded_warning import read
from qualify_inkling import file_hash
from shot_preparation import metres

OUT = MATCHES/'early-midfield-cover-on-a-central-carry'


def inspect(path):
    game = load_match(path)
    rows = game['decisions'] + [dict(state=game['final_state'])]
    later = dict(starts(game['decisions']))
    events = []
    for t,info in openings(game['decisions']):
        s = rows[t]['state']
        outside,inner,regain,ga = None,None,None,None
        held = 0
        for j in range(t+1,len(rows)):
            z = rows[j]['state']
            if z['score'] != s['score']:
                if z['score'][1] > 0:
                    ga = j-t
                break
            if z['mode'] != 'normal':
                break
            held = held+1 if z['possession'][0] == 0 else 0
            if held >= 5:
                regain = j-t
                break
            if j in later and outside is None:
                outside = j-t
            x,y = metres(z['ball'])
            if z['possession'][0]==1 and x+54.4<=28 and abs(y)<=20 and inner is None:
                inner = j-t
        events.append(dict(seed=game['seed'],tick=t,**info,later_chase_ticks=outside,
            central_entry_ticks=inner,steady_regain_ticks=regain,first_goal_ticks=ga))
    assert sum(v['first_goal_ticks'] is not None for v in events) <= 1
    return events,game['score']


def summary(rows):
    def count(rs):
        enter = [x['central_entry_ticks']/10 for x in rs if x['central_entry_ticks'] is not None]
        return dict(attacks=len(rs),central_entries=len(enter),median_s_to_entry=median(enter) if enter else None,
            later_recovery_cues=sum(x['later_chase_ticks'] is not None for x in rs),
            regains_by_8s=sum(x['steady_regain_ticks'] is not None and x['steady_regain_ticks']<=80 for x in rs),
            first_goals=sum(x['first_goal_ticks'] is not None for x in rs))
    return dict(all=count(rows),midfield_screen={str(b):count([r for r in rows if r['screened']==b]) for b in (True,False)},
        controlled_role={role:count([r for r in rows if r['role']==role]) for role in ('midfielder','back','forward')},
        chasing=count([r for r in rows if r['trailing']]))


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(MATCHES/'design.json')
    groups={g:plan[g] for g in ('screen','confirmation')}
    groups['fresh']=read(FRESH/'design.json')['seeds']
    frozen_json(OUT/'design.json',dict(groups=groups,method=(
        'Before the first concession, mark the first sustained central carry per attack 30 to 55 m '
        'from our goal line, within 24 m of the middle, before any controlled central entry in this '
        'attack. The same rival has advanced at least 2.5 m '
        'in 1.5 s, bridging up to three unowned ticks. Read current midfield geometry before counting '
        'future central entries, later central-chase warnings and first goals. End an attack at a score, '
        'restart or five consecutive ticks of our control. These are observational rates.')))
    digest=file_hash(MATCHES/'player/features.json')
    totals={}
    for group,blocks in groups.items():
        paths=[]
        for i,seeds in enumerate(blocks,1):
            folder=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
            while not (folder/'verified-decisions.json').exists():
                sleep(10)
            assert file_hash(folder/'features.json')==digest
            assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
            paths.extend(folder/f'match-{seed}.json' for seed in seeds)
        with ProcessPoolExecutor(2) as pool:
            batch=list(pool.map(inspect,paths))
        records=[r for rs,_ in batch for r in rs]
        save(OUT/(group+'-attacks.json'),records)
        totals[group]=dict(fixtures=len(batch),first_concessions=sum(s[1]>0 for _,s in batch),**summary(records))
        save(OUT/'results.json',totals)
        print(group,totals[group],flush=True)


if __name__=='__main__':
    main()
