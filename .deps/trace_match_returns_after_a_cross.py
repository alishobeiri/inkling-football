"""Separate single changed crossing decisions from games with several changed decisions."""
from collections import Counter
from time import sleep

from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from qualify_central_runner_cross import OUT


def window(game,t):
    return game['decisions'][t]['state']['score'] if t<len(game['decisions']) else game['final_state']['score']


def trace(phase,blocks):
    official=read(OUT/(phase+'.json'))
    official_scores={p['seed']:p for p in official['pairs']}
    pairs=[]
    for idx,seeds in enumerate(blocks,1):
        d=OUT/f'{phase}-{idx}'
        for seed in seeds:
            a,b=(load_match(d/side/f'match-{seed}.json') for side in ('current','challenger'))
            reported=official_scores[seed]
            assert reported['current']==a['score'] and reported['challenger']==b['score']
            changes=[i for i,r in enumerate(b['decisions']) if (tag:=r.get('central_runner_cross'))
                     and r['reply']!=tag['original']]
            first=changes[0] if changes else None
            assert reported['first']==first
            pair=dict(seed=seed,changes=changes,usual=a['score'],crossing=b['score'])
            if first is not None:
                r=b['decisions'][first];initial=r['state']['score']
                assert r['state']==a['decisions'][first]['state']
                assert r['central_runner_cross']['original']==a['decisions'][first]['reply']
                pair.update(first_button=r['reply'],usual_button=a['decisions'][first]['reply'],score_at_change=initial)
                for name,t in (('8s',first+80),('30s',first+300),('full_time',len(b['decisions']))):
                    u,v=window(a,t),window(b,t)
                    pair[name]=dict(usual=[x-y for x,y in zip(u,initial,strict=True)],
                                    crossing=[x-y for x,y in zip(v,initial,strict=True)],
                                    changed_once=sum(i<t for i in changes)==1,
                                    complete_window=name=='full_time' or t<=len(b['decisions']))
            pairs.append(pair)
    counts=Counter()
    for p in pairs:
        counts['unchanged' if not p['changes'] else 'single_change' if len(p['changes'])==1 else 'multiple_changes']+=1
    windows={}
    for name in ('8s','30s','full_time'):
        eligible=[p[name] for p in pairs if p['changes'] and p[name]['changed_once'] and p[name]['complete_window']]
        windows[name]=dict(positions=len(eligible),
            goals={k:[sum(z[k][j] for z in eligible) for j in range(2)] for k in ('usual','crossing')})
    one=[p for p in pairs if len(p['changes'])==1]
    return dict(fixtures=counts,only_one_changed_action=windows,
                final_results_in_single_change_games={k:score_totals([p[k] for p in one]) for k in ('usual','crossing')},
                pairs=pairs)


def main():
    report={}
    for phase,blocks in ((k,read(OUT/'design.json')[k]) for k in ('screen','confirmation')):
        if phase=='confirmation' and not read(OUT/'screen.json')['passed']:
            break
        while not (OUT/(phase+'.json')).exists():
            sleep(5)
        report[phase]=trace(phase,blocks)
        save(OUT/'score-after-the-crossing-choice.json',report)
        print(phase,report[phase]['fixtures'],report[phase]['only_one_changed_action'],flush=True)


if __name__=='__main__':
    main()
