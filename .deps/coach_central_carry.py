"""Let the two coaches use the development replays, then test their instructions on separate games."""
from collections import Counter
from pathlib import Path
import json
import subprocess
import sys
from time import sleep

from bootstrap_support_role import wait
from branch_return_run import collect
from central_carry_cover import menu
from compare_clean_defenses import frozen_json
from hard_defense_rl import SYSTEM
from match_store import load_match,save
from play_crowded_warning import read
from qualify_inkling import ROOT
from replay_central_carry_cover import H, NEW, OLD, PASS, OUT as REPLAY, openings, outcome
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player

OUT=REPLAY/'after-coaching'


def draft():
    from dotenv import load_dotenv
    from football_loop import coach
    load_dotenv(ROOT/'.env')
    development=read(REPLAY/'results.json')['development']['all']
    examples={}
    for path in sorted(OLD.glob('screen-*/current/match-*.json')):
        g=load_match(path)
        for r in read(REPLAY/'development'/path.name.replace('match-','seed-'))['records']:
            variants=r['choices']
            if len(set(variants.values()))==1:
                continue
            scores={k:{m:a['outcomes'][m] for m in ('goals_against','goals_for','stable_regain_by_8s','box_before_regain')}
                    for k,a in r['arms'].items()}
            base,considered=(scores[variants[z]] for z in ('usual','valued'))
            delta=(base['goals_against']-considered['goals_against'],
                   int(considered['stable_regain_by_8s'])-int(base['stable_regain_by_8s']))
            kind='better' if delta>(0,0) else 'worse' if delta<(0,0) else 'level'
            group=examples.setdefault(kind,[])
            if len(group)<3:
                tag=r['tag']
                cue={k:tag[k] for k in ('actor','carrier','early','depth','gap')}
                _,text,_=menu(g,r['tick'],cue,tag['original'])
                group.append(dict(observation=text,sampled_choices=variants,results_by_button=scores))
    evidence=dict(development=development,examples=examples)
    save(OUT/'evidence.json',evidence)
    request=('Write one standalone defensive instruction of 55 words or fewer for a recovering outfielder '
             'who is behind a carrier running toward our box. Inkling sees projected distances to the carrier, '
             'the inside blocking point and sometimes a pass lane, plus the estimated next shirt for a switch. '
             'Use only the displayed actions. Emphasize how to choose between two actual routes or a handoff. '
             'The keeper remains under normal game control. No general attacking advice, symbols for actions, '
             'invented thresholds or claims about which shirt is guaranteed. The eight-second outcomes below '
             'use the same native state and only the first button changes. These are all the aggregate results '
             'from development and up to three illustrative changed decisions of each sign. '+json.dumps(evidence))
    samples=sorted(OLD.glob('screen-1/current/match-*.json'))[:2]
    text=coach([load_match(p) for p in samples],OUT,request)
    (OUT/'fable.txt').write_text(text.strip()+'\n')


def coached_openings(game):
    advice=[(OUT/(n+'.txt')).read_text().strip() for n in ('astra','fable')]
    # The coach changes the visible instruction. Both prompts keep the specialist's exact system and weights.
    result=[]
    for t,kind,_,text,tag in openings(game):
        texts=[hint+'\n\n'+text for hint in advice]
        result.append((t,kind,*texts,tag))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    groups=[('replication',PASS,'confirmation'),('prospective',NEW,'screen')]
    frozen_json(OUT/'design.json',dict(training=read(OLD/'design.json')['screen'],
        held={name:read(study/'design.json')[stage] for name,study,stage in groups},method=(
        'Use only the first forty native replay fixtures for both coaches. Astra drafts, Fable sees its draft '
        'and the same evidence. On the two disjoint comparisons prepend each instruction to exactly the same '
        'numerical observation. Preserve the system and the trained defensive checkpoint. Match seed, tick, '
        'available actions and ordinary button to each prior uncoached branch. Verify eight seconds of reactive '
        'play and compare each coach to that exact uncoached decision.')))
    while not (REPLAY/'results.json').exists() or 'development' not in read(REPLAY/'results.json'):
        sleep(10)
    if not (OUT/'fable.txt').is_file():
        subprocess.run([str(ROOT/'.football/bin/python'),__file__,'--draft'],check=True)
    summaries={}
    for name,study,stage in groups:
        cache=cached_player(H/'player')
        assert SYSTEM in cache.specialists
        totals={k:Counter() for k in ('usual','uncoached','astra','fable')}
        differences=Counter()
        try:
            for j,seeds in enumerate(read(study/'design.json')[stage],1):
                folder=study/f'{stage}-{j}'/'current'
                wait(folder/'verified-decisions.json')
                paths=[folder/f'match-{s}.json' for s in seeds]
                records=collect(paths,name,cache,OUT,__file__)
                reference={}
                for p in paths:
                    target=REPLAY/name/p.name.replace('match-','seed-')
                    wait(target)
                    for r in read(target)['records']:
                        reference[r['seed'],r['tick']]=r
                assert set(reference)=={(r['seed'],r['tick']) for r in records}
                for r in records:
                    orig=reference[r['seed'],r['tick']]
                    assert orig['choices']['usual']==r['choices']['usual']
                    assert set(r['choices'].values())<=set(orig['tag']['options'])
                    for key in r['arms'].keys() & orig['arms'].keys():
                        assert r['arms'][key]==orig['arms'][key]
                    for arm,key,rec in [('usual','usual',r),('uncoached','valued',orig),('astra','basic',r),('fable','valued',r)]:
                        button=rec['choices'][key]
                        totals[arm].update(rec['arms'][button]['outcomes'])
                        differences[arm]+=button!=orig['choices']['valued']
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        summaries[name]=dict(arms=totals,changed_from_uncoached=differences)
        save(OUT/'results.json',summaries)
        print(name,summaries[name],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--draft']:
        draft()
    elif sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,coached_openings,(SYSTEM,SYSTEM),outcome)
    else:
        main()
