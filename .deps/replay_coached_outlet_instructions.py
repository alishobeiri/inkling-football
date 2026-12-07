"""Compare the two post-match coaches with the existing prompt on identical pass decisions."""
from collections import Counter
from pathlib import Path
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from coach_after_outlet_matches import FOLDER
from compare_clean_defenses import frozen_json
from hard_demonstration_read import SYSTEM
from match_store import save
from play_crowded_warning import read
from qualify_coached_delivery import OUT as PLAYER
from qualify_hard_demonstration_read import OUT as ARCHIVE
from qualify_own_half_outlet_evidence import OUT as PASS
from replay_outlet_options_on_fresh_games import cases, replay_menus
from sampling_protocol import MENU_SUFFIX
from test_counterattack_outlet_context import cached_player

OUT=FOLDER/'matched-decisions'


def systems():
    return tuple(SYSTEM.removesuffix(MENU_SUFFIX)+' '+(FOLDER/(name+'.txt')).read_text().strip()+MENU_SUFFIX
                 for name in ('astra','fable'))


def openings(game):
    cfg=read(ARCHIVE/'design.json')['context']
    return [(t,kind,valued,valued,tag) for t,kind,_,valued,tag in cases(game,cfg)]


def main():
    OUT.mkdir(exist_ok=True)
    plan=[('archive',ARCHIVE,'screen'),('independent',PASS,'confirmation')]
    labels={'usual':'ordinary','uncoached':'first_outlet_prompt','basic':'astra','valued':'fable'}
    frozen_json(OUT/'design.json',dict(arms=labels,systems=list(systems()),fixtures={
        name:read(study/'design.json')[group] for name,study,group in plan},
        method='Sample one fresh pass and one pending kick where available per verified reference fixture. '
        'Compare ordinary play, the original outlet-risk prompt and each coach’s own wording. All three see '
        'the same buttons in the same order and identical numerical evidence. Vary the first actual hosted '
        'choice, then play eight seconds with the same reacting reference player and verify every native state. '
        'The second set excludes every fixture used for the coaching feedback.'))
    result={}
    for name,study,group in plan:
        cache=cached_player(PLAYER/'player')
        try:
            records=[]
            for i,seeds in enumerate(read(study/'design.json')[group],1):
                folder=study/f'{group}-{i}'/'current'
                wait(folder/'verified-decisions.json')
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                records.extend(collect([folder/f'match-{s}.json' for s in seeds],name,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        result[name]={}
        for kind in ('all','fresh','pending'):
            subset=[r for r in records if kind=='all' or r['kind']==kind]
            totals={}
            for arm,label in labels.items():
                counts=Counter()
                for r in subset:
                    key=r['choices'][arm]
                    counts.update(r['arms'][key]['outcomes'])
                    counts['different_from_original_outlet_prompt']+=key!=r['choices']['uncoached']
                totals[label]=counts
            result[name][kind]=dict(positions=len(subset),arms=totals)
        save(OUT/'results.json',result)
        print(name,result[name]['all'],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,openings,systems(),reference_system=SYSTEM)
    else:
        main()
