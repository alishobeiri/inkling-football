"""Let Inkling react after a close carrying decision, comparing ordinary and coached wording."""
from collections import Counter
from pathlib import Path
from random import Random
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from carrier_under_pressure import SYSTEM, briefing
from coach_carrier_under_pressure import FOLDER
from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from probe_carry_after_reception import CHAMPION, OUT as CARRY
from qualify_hard_demonstration_read import OUT as FIRST
from qualify_own_half_outlet_evidence import OUT as SECOND
from replay_hard_game_choices import HORIZON, measures
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player

OUT=CARRY/'hosted-carry-choices'


def openings(game, cfg):
    rows=game['decisions']
    options=[]
    next_tick=0
    for tick,r in enumerate(rows[:-HORIZON]):
        if tick<next_tick:
            continue
        menu=briefing(rows,tick,r['reply'],cfg)
        if menu:
            text,tag=menu
            options.append((tick,'close carry',text,text,tag))
            next_tick=tick+30
    rng=Random(game['seed']+831477)
    rng.shuffle(options)
    chosen=[]
    for item in options:
        if all(abs(item[0]-other[0])>=HORIZON for other in chosen):
            chosen.append(item)
        if len(chosen)==2:break
    return sorted(chosen)


def outcome(states, initial):
    stats=measures(states,initial)
    uninterrupted=True
    kept=True
    for j,s in enumerate(states[:30]):
        if s['mode']!='normal' or s['score']!=initial['score']:
            uninterrupted=False
            break
        if s['possession'][0]==1:
            kept=False
            break
    stats.update(lost_in_three_seconds=not kept,
                 retained_at_three_seconds=bool(kept and uninterrupted and states[29]['possession'][0]==0))
    return stats


def engine(path,group):
    cfg=read(CARRY/'ranking.json')
    replay_menus(path,group,OUT,lambda game:openings(game,cfg),(SYSTEM,(FOLDER/'system.txt').read_text()),outcome)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(
        studies=[str(f.relative_to(CHAMPION.parents[1])) for f in (FIRST,SECOND)],
        plan='On two independent sets of forty hard fixtures, choose up to two eligible challenges per fixture before reading future play. Compare ordinary play and the actual buttons selected with or without the coaches’ wording. Keep all subsequent decisions reactive under the same promoted player. Measure eight-second goals and possession plus three-second losses and retention.'))
    wait(CARRY/'ranking.json')
    wait(FOLDER/'system.txt')
    report={}
    for group,study in [('first',FIRST),('repeat',SECOND)]:
        cache=cached_player(CHAMPION/'player')
        try:
            events=[]
            for block,seeds in enumerate(read(study/'design.json')['screen'],1):
                path=study/f'screen-{block}'/'current'
                wait(path/'verified-decisions.json')
                assert sorted(r['seed'] for r in read(path/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                events.extend(collect([path/f'match-{s}.json' for s in seeds],group,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():specialist.db.close()
        totals={}
        for arm in ('usual','basic','valued'):
            c=Counter()
            for e in events:
                c.update(e['arms'][e['choices'][arm]]['outcomes'])
                c['changes']+=e['choices'][arm]!=e['choices']['usual']
            totals[arm]=c
        report[group]=dict(positions=len(events),totals=totals)
        save(OUT/'results.json',report)
        print(group,report[group],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
