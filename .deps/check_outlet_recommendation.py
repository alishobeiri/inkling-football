"""Check whether Inkling still selects the proposed outlet when its explicit endorsement is removed."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from confirm_secure_regain_pass import OUT as BRANCH,SOURCE,LEARN
from evaluate_inkling import DecisionCache
from match_store import load_match
from play_crowded_warning import read
from sampling_protocol import displayed_keys
from settled_regain_outlet import SYSTEM,offer
from phase_controls import keys_for,options

OUT=BRANCH/'prompt-check'


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method='On exactly the 70 completed fresh forks, keep the observed game facts and the two legal buttons. Remove the sentence identifying the ranked favorite; also test reversed display order. Use the same trained Inkling sampler and sampling protocol. Each opening action already has a separately verified independently reacting continuation. These are post-hoc prompt diagnostics on known fixtures, outside any promotion decision.'))
    source=SOURCE/'first-1/current'
    cache=DecisionCache(CACHE,'',(source/'sampler-checkpoint.txt').read_text().strip())
    cfg=read(LEARN/'model.json')
    values=[]
    try:
        for path in sorted(BRANCH.glob('set-*/seed-*.json')):
            seed=int(path.stem[5:]);idx=path.parent.name[-1]
            branch=read(path)['records']
            if not branch:continue
            game=load_match(SOURCE/f'first-{idx}'/'current'/f'match-{seed}.json')
            for r in branch:
                t=r['tick'];text,tag=offer(game['decisions'],t,r['tag']['original'],cfg)
                assert tag==r['tag'] and r['chosen']==tag['alternative']
                before,more=text.split('Similar replays favored ',1)
                _,menus=more.split('. '+tag['options'][0]+'=',1)
                menu=tag['options'][0]+'='+menus
                parts=menu.split(' | ')
                neutral=before+menu
                reversed_text=before+' | '.join(reversed(parts))
                reversed_endorsed=text.removesuffix(menu)+' | '.join(reversed(parts))
                assert text.endswith(menu)
                assert list(displayed_keys(neutral,keys_for(*options(game['features']))))==tag['options']
                assert list(displayed_keys(reversed_text,keys_for(*options(game['features']))))==list(reversed(tag['options']))
                assert list(displayed_keys(reversed_endorsed,keys_for(*options(game['features']))))==list(reversed(tag['options']))
                values.append((r,text,neutral,reversed_text,reversed_endorsed))
        def sample(item):
            r,text,neutral,reversed_text,reversed_endorsed=item
            assert cache.choose(text,SYSTEM)==r['chosen']
            picks={key:cache.choose(msg,SYSTEM) for key,msg in [('neutral',neutral),('reversed',reversed_text),('endorsed_reversed',reversed_endorsed)]}
            assert all(k in r['tag']['options'] for k in picks.values())
            return r,picks
        totals={k:Counter() for k in ('endorsed','neutral','reversed','endorsed_reversed')}
        disagree=0;records=[]
        with ThreadPoolExecutor(8) as pool:
            for r,picks in pool.map(sample,values):
                disagree+=picks['neutral']!=picks['reversed']
                for kind,k in dict(endorsed=r['chosen'],**picks).items():
                    a=r['arms']['read' if k==r['chosen'] else 'current']
                    totals[kind].update(chose_ranked=k==r['chosen'],own_half_loss=a['own_half_loss'],outlet=a['outlet'],
                                        safe_outlet=a['outlet'] and not a['own_half_loss'],gf=a['gf'],ga=a['ga'])
                records.append(dict(seed=r['seed'],tick=r['tick'],ordinary=r['tag']['original'],ranked=r['chosen'],**picks))
        primary={k:v for k,v in totals.items() if k!='endorsed_reversed'}
        primary_records=[{k:v for k,v in x.items() if k!='endorsed_reversed'} for x in records]
        report=dict(n=len(values),totals=primary,order_changed_action=disagree,records=primary_records)
        frozen_json(OUT/'results.json',report)
        frozen_json(OUT/'endorsed-order.json',dict(n=len(values),totals=totals['endorsed_reversed'],
            changed=sum(x['endorsed_reversed']!=x['ranked'] for x in records),records=records))
        print(len(values),totals,disagree,flush=True)
    finally:cache.db.close()


if __name__=='__main__':main()
