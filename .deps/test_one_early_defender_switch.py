"""Isolate a single native switch, including positions where neither prompt selects it."""
from collections import Counter
from pathlib import Path
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from replay_central_carry_cover import H,OLD,NEW,PASS,OUT as ORIG,openings,outcome
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player

OUT=ORIG/'one-native-switch'


def needed(game,group):
    seen={r['tick']:r for r in read(ORIG/group/f"seed-{game['seed']}.json")['records']}
    events=openings(game)
    assert set(seen)=={e[0] for e in events}
    result=[]
    for t,kind,plain,detailed,tag in events:
        record=seen[t]
        assert record['tag']==tag
        if 'w' not in record['arms']:
            options=list(dict.fromkeys([tag['original'],'w']))
            result.append((t,kind,plain,detailed,dict(tag,options=options)))
    return result


def summary(rows):
    result={}
    for group,subset in [('all',rows),('switch_offered',[r for r in rows if r['offered']]),
                         ('switch_omitted',[r for r in rows if not r['offered']]),
                         ('early',[r for r in rows if r['early']])]:
        totals={}
        for arm in ('usual','switch'):
            c=Counter()
            for r in subset:
                c.update(r[arm])
            totals[arm]=c
        result[group]=dict(positions=len(subset),actual_new_shirt=sum(r['changed_shirt'] for r in subset),
            actual_goal_side_after_switch=sum(r['next_goal_side'] for r in subset),arms=totals)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    groups=[('development',OLD,'screen'),('replication',PASS,'confirmation'),('prospective',NEW,'screen')]
    frozen_json(OUT/'design.json',dict(seeds=read(ORIG/'design.json')['seeds'],
        method='At every sampled early central-carry menu, compare the verified usual button with exactly one '
        'native switch. The simulator picks the new defender. Every subsequent button comes from the same '
        'reacting hosted incumbent. Reuse a previously native-verified switch branch if any earlier prompt '
        'already chose it, otherwise replay it explicitly and verify every native state. Include switches the '
        'guarded prompt did not offer. Count regains, goals allowed and the new shirt. This forced opening '
        'estimates its causal effect; it is separate from autonomous Inkling match results.'))
    result={}
    for group,study,stage in groups:
        cache=cached_player(H/'player')
        rs=[]
        try:
            for block,seeds in enumerate(read(study/'design.json')[stage],1):
                folder=study/f'{stage}-{block}'/'current'
                wait(folder/'verified-decisions.json')
                paths=[folder/f'match-{seed}.json' for seed in seeds]
                for p in paths:
                    wait(ORIG/group/p.name.replace('match-','seed-'))
                extras=collect(paths,group,cache,OUT,__file__)
                lookup={(r['seed'],r['tick']):r for r in extras}
                for path in paths:
                    for r in read(ORIG/group/path.name.replace('match-','seed-'))['records']:
                        initial=r['choices']['usual']
                        if 'w' in r['arms']:
                            switched=r['arms']['w']
                        else:
                            new=lookup.pop((r['seed'],r['tick']))
                            assert new['arms'][initial]==r['arms'][initial] and new['choices']['switch']=='w'
                            switched=new['arms']['w']
                        rs.append(dict(seed=r['seed'],tick=r['tick'],early=r['tag']['early'],
                            offered='w' in r['tag']['options'],changed_shirt=r['audit']['switch_next_actor']!=r['tag']['actor'],
                            next_goal_side=r['audit']['switch_next_goal_side'],usual=r['arms'][initial]['outcomes'],
                            switch=switched['outcomes']))
                assert not lookup
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        result[group]=summary(rs)
        save(OUT/(group+'-comparison.json'),rs)
        save(OUT/'results.json',result)
        print(group,result[group]['all'],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        label=sys.argv[3]
        replay_menus(Path(sys.argv[2]),label,OUT,lambda g:needed(g,label),None,outcome,
                     diagnostic_buttons=dict(switch='w'))
    else:
        main()
