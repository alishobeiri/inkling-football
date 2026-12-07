"""Could the other displayed move have prevented the first conceded goal in the same eight seconds?"""
from collections import Counter, defaultdict
from pathlib import Path
from time import sleep
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from find_defensive_choices_before_the_first_change import OUT as REVIEW
from match_store import load_match,save
from play_crowded_warning import read
from qualify_unranked_defender_options import OUT as STUDY
from replay_first_defender_at_loss import outcomes
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player
from unranked_defender_options import menu

OUT=REVIEW/'other-button-on-the-identical-attack'


def choose_opening(case):
    possible=case['opportunities']
    shown=[r for r in possible if r['shown']]
    # Last actual decision before the goal; on an attack with no prompt, use the first
    # eligible missed observation, chosen without testing possible effects.
    return shown[-1] if shown else possible[0] if possible else None


def engine(path,group):
    case=next(v for v in read(REVIEW/'results.json')[group]['cases'] if v['seed']==int(path.stem[6:]))
    picked=choose_opening(case)
    current=load_match(path.parent.parent/'current'/path.name)
    def cases(g):
        if not picked or picked['tick']+80>=len(g['decisions']):
            return
        t=picked['tick']
        r=g['decisions'][t]
        assert r['state']==current['decisions'][t]['state'] and r['reply']==picked['original']
        _,tag=menu(current,t,r['reply'])
        other=next(k for k in tag['options'] if k!=r['reply'])
        assert 0<case['concession']-t<=80
        yield t,case['reason'],'','',dict(options=tag['options'],other=other)
    replay_menus(path,group,OUT,cases,(),outcomes,diagnostic_buttons=lambda tag:dict(alternative=tag['other']))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method=(
        'Diagnostic on goals conceded before the first changed defensive choice. Take the last displayed '
        'decision within eight simulator seconds of each goal. If none appeared, take the earliest '
        'missed opportunity in that window. Keep the observed score, shirt, ball, teammates and opponent '
        'identical through that decision. Re-run the actual and alternative button independently through '
        'eight seconds, following normal hosted Inkling after the first button in both. A score avoided '
        'within the window does not establish what happens at full time. These cases were selected after '
        'concessions and cannot establish a policy win rate.')))
    report={}
    for group in ('screen','confirmation'):
        if group=='confirmation' and not read(STUDY/'screen.json')['passed']:
            break
        while not (REVIEW/'results.json').exists() or group not in read(REVIEW/'results.json'):
            sleep(6)
        cases=read(REVIEW/'results.json')[group]['cases']
        ids={r['seed'] for r in cases}
        paths=[p for p in STUDY.glob(f'{group}-*/challenger/match-*.json') if int(p.stem[6:]) in ids]
        assert len(paths)==len(cases)
        records=[]
        if paths:
            cache=cached_player(paths[0].parent)
            try:
                records=collect(paths,group,cache,OUT,__file__)
            finally:
                cache.db.close()
                for specialist in cache.specialists.values():
                    specialist.db.close()
        parts=defaultdict(Counter)
        details=[]
        for r in records:
            a,b=(r['arms'][r['choices'][k]]['outcomes'] for k in ('usual','alternative'))
            assert a['goals_against']>0
            for name in ('all',r['kind']):
                c=parts[name]
                c['situations']+=1
                c['concession_avoided_in_8s']+=b['goals_against']==0
                c['alternative_goals_conceded']+=b['goals_against']
                c['usual_goals_conceded']+=a['goals_against']
                c['alternative_stable_regain']+=b['stable_regain_by_8s']
                c['usual_stable_regain']+=a['stable_regain_by_8s']
            details.append(dict(seed=r['seed'],tick=r['tick'],reason=r['kind'],choices=r['choices'],
                                usual=a,alternative=b))
        report[group]=dict(first_goals=len(cases),compared=len(records),by_reason=parts,events=details)
        save(OUT/'results.json',report)
        print(group,dict(parts),flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
