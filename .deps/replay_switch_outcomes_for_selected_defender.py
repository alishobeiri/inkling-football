"""Show the promoted defender measured outcomes of switching from comparable central runs."""
from collections import Counter
from pathlib import Path
from time import sleep
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from estimate_switch_value_on_central_runs import OUT as VALUES
from hard_defense_rl import LABELS,SYSTEM
from match_store import save
from opponent_receiver import probabilities,weights
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT as PLAYER
from replay_central_carry_cover import openings, outcome
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import displayed_keys
from short_pass_projection import projected
from switch_forecast import encode
from test_counterattack_outlet_context import cached_player
from verify_new_defender_on_unseen_hard_games import OUT as FRESH

OUT=PLAYER/'switch-when-cover-is-likely'


def contexts(game):
    results=[]
    values=read(VALUES/'values.json')
    rows=game['decisions']
    cfg=game['features']['reachable_handoff']
    for t,kind,_,detailed,tag in openings(game):
        s=rows[t]['state']
        x,mask=encode(s,rows[max(0,t-12):t])
        p=probabilities(x,mask,weights(cfg['path'],cfg['sha256']))
        target_x=projected(s,'theirs',tag['carrier'],1)[0]
        cover=sum(float(p[j]) for j,on in enumerate(s['ours_active']) if on and j not in (0,tag['actor']) and
                  projected(s,'ours',j,1)[0]<=target_x)
        options=list(tag['options'])
        if 'w' not in options:
            if cover<.7:
                continue
            options.append('w')
            detailed+=' | w=request a defender switch'
        cell=values.get(f"{int(tag['gap']<=5)}-{int(cover>=.7)}")
        if not cell:
            continue
        detailed=f"The usual button here is {LABELS[tag['original']].replace('_',' ')}. "+detailed
        u,v=cell['usual'],cell['switch']
        n=cell['cases']
        added=(f"One switch has a {cover:.0%} estimated chance of giving @ to an outfielder goal-side "
               f"of their carrier. In {n} similar hard replays over 8 s, the usual button conceded "
               f"{u['goals_against']} and recovered possession {u['stable_regain_by_8s']} times. One switch "
               f"conceded {v['goals_against']} and recovered possession {v['stable_regain_by_8s']} times. ")
        enhanced=added+detailed
        assert all(list(displayed_keys(v,prompt_keys(SYSTEM)))==options for v in (detailed,enhanced))
        results.append((t,kind,detailed,enhanced,dict(tag,options=options)))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    if not read(PLAYER/'decision.json')['qualified']:
        return
    stages=read(PLAYER/'design.json')
    new=read(FRESH/'design.json')['seeds']
    frozen_json(OUT/'design.json',dict(confirmation=stages['confirmation'],fresh=new,
        training=read(VALUES/'design.json')['seeds']['development'],method=(
        'On two disjoint forties played by the newly selected first-defender profile, replay central '
        'chases where the original early menu offers a switch or the probability of gaining a goal-side '
        'outfielder is at least 70%. Compare the usual button and two identical menus; only the second '
        'displays the handoff probability and actual prior eight-second switch/regain/concession counts '
        'from the older training forty in the same gap and cover-probability group. Reactions thereafter '
        'use the full selected defender. Verify each native state. Never automatically choose Switch.')))
    totals={}
    for phase,blocks in [('confirmation',stages['confirmation']),('fresh',new)]:
        cache=cached_player(PLAYER/'player')
        rs=[]
        try:
            for i,seeds in enumerate(blocks,1):
                folder=PLAYER/f'confirmation-{i}'/'challenger' if phase=='confirmation' else FRESH/f'block-{i}'
                while not (folder/'verified-decisions.json').exists():
                    sleep(10)
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                rs.extend(collect([folder/f'match-{s}.json' for s in seeds],phase,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        arms={k:Counter() for k in ('usual','basic','valued')}
        for r in rs:
            for name,a in arms.items():
                key=r['choices'][name]
                a.update(r['arms'][key]['outcomes'])
                a['switched']+=key=='w'
                a['changed_from_geometry']+=key!=r['choices']['basic']
        totals[phase]=dict(positions=len(rs),arms=arms)
        save(OUT/'results.json',totals)
        print(phase,totals[phase],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,contexts,(SYSTEM,SYSTEM),outcome)
    else:
        main()
