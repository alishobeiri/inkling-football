"""Hold the proposed buttons and their values fixed, and test showing the possible outlet on each heading."""
from collections import Counter
from pathlib import Path
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from carrier_under_pressure import briefing
from coach_carrier_under_pressure import FOLDER
from compare_clean_defenses import frozen_json
from learn_carrying_outlet_routes import OUT as LEARN
from match_store import save
from play_crowded_warning import read
from qualify_coached_delivery import OUT as PARENT
from qualify_hard_demonstration_read import OUT as OLD
from qualify_own_half_outlet_evidence import OUT as FRESH
from replay_close_carry_advice import openings as sample, outcome
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player

OUT=LEARN/'hosted-outlets'


def openings(game):
    cfg=read(LEARN/'ranking.json')
    hidden=dict(cfg,describe_routes=False)
    result=[]
    for tick,kind,_,text,tag in sample(game,cfg):
        shorter,other=briefing(game['decisions'],tick,tag['original'],hidden)
        assert tag==other
        result.append((tick,kind,shorter,text,tag))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    plan=[('first',OLD,'screen','current',PARENT/'player'),('repeat',FRESH,'confirmation','challenger',FRESH/'player')]
    frozen_json(OUT/'design.json',dict(fixtures={k:read(study/'design.json')[group] for k,study,group,_,_ in plan},
        method='Sample two nonoverlapping close challenges per game when available. Offer the exact same pair of '
        'buttons from the receiver-aware ranking and the same estimated changes in loss, advancement and teammate '
        'contact. Vary only whether the screen identifies the possible recipient, progress upfield and marking '
        'on the pass or the outlet a turn could face. Use the same coached Inkling system. Compare with ordinary '
        'play over eight reactive seconds and native replay. The second set uses the full new passing prompt.'))
    result={}
    for label,study,group,arm,profile in plan:
        cache=cached_player(profile)
        cases=[]
        try:
            for i,seeds in enumerate(read(study/'design.json')[group],1):
                folder=study/f'{group}-{i}'/arm
                wait(folder/'verified-decisions.json')
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                cases.extend(collect([folder/f'match-{s}.json' for s in seeds],label,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        arms={}
        for k in ('usual','basic','valued'):
            c=Counter()
            for r in cases:
                button=r['choices'][k]
                c.update(r['arms'][button]['outcomes'])
                c['different_from_usual']+=button!=r['choices']['usual']
                c['different_from_no_destination']+=button!=r['choices']['basic']
            arms[k]=c
        result[label]=dict(positions=len(cases),arms=arms)
        save(OUT/'results.json',result)
        print(label,result[label],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        system=(FOLDER/'system.txt').read_text()
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,openings,(system,system),outcome)
    else:
        main()
