"""Compare the qualified escape pass context against the selected player from kickoff."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from confirm_secure_regain_pass import OUT as PROBE
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from play_crowded_warning import read
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences
from settled_regain_outlet import SYSTEM
from study_second_defender import OUT as STUDY,LEDGER,BASE
from train_secure_regain_pass import OUT as LEARN

OUT=LEARN/'fresh-full-matches'
CURRENT=BASE/'full-hard-matches/player'


def prepare():
    OUT.mkdir(exist_ok=True)
    dest=OUT/'player'
    dest.mkdir(exist_ok=True)
    cfg=read(CURRENT/'features.json')
    cfg['lead_contact']['secure_regain_pass']=dict(system=SYSTEM,**read(LEARN/'model.json'))
    frozen_json(dest/'features.json',cfg)
    for n in ('sampler-checkpoint.txt','tactics.txt'):
        if not (dest/n).exists():shutil.copyfile(CURRENT/n,dest/n)
        assert file_hash(CURRENT/n)==file_hash(dest/n)
    path=OUT/'design.json'
    if not path.exists():
        used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
        for seedset in read(STUDY/'narrow-lead-independent/design.json')['confirmation']:used.update(seedset)
        rng=Random('secure outlet after five ticks independent full matches');seeds=[]
        while len(seeds)<80:
            n=rng.randrange(1000000,1900000000)
            if n not in used and n%2==len(seeds)%2:seeds.append(n);used.add(n)
        frozen_json(path,dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])],
            method='Only run after the independently reacting fresh branches qualify. Play both frozen profiles against forty new identical hard seeds. Measure wins, clean wins, goals, all own-half losses before the next stoppage and completed passes. For promotion require no lower wins, clean wins or goal difference and no additional concessions, plus strictly more clean wins or fewer concessions in two separate forties. Verify all 3,001 native states and sampled actions in every match.'))
    return dest,read(path)


def loss_count(g):
    last=None;lost=0
    for row in g['decisions']:
        s=row['state']
        if s['mode']!='normal':last=None
        elif s['possession'][0]==0:last=s['ball'][0]
        elif s['possession'][0]==1 and last is not None:
            lost+=last<0
            last=None
    return lost


def compare(stage,cfg,dest):
    seeds=cfg[stage]
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(play,stage,arm,profile,seeds,OUT) for arm,profile in [('current',CURRENT),('outlet',dest)]]
        for job in jobs:job.result()
    pairs=[];offered=changed=0;actions=Counter()
    totals={name:Counter() for name in ('current','outlet')}
    for j,block in enumerate(seeds,1):
        for seed in block:
            name=f'match-{seed}.json'
            a,b=[load_match(OUT/f'{stage}-{j}'/k/name) for k in ('current','outlet')]
            for row in b['decisions']:
                if tag:=row.get('secure_regain_pass'):
                    assert row['reply'] in tag['options'] and tag['alternative'] in ('p','l')
                    offered+=1;changed+=row['reply']!=tag['original'];actions[row['action']]+=1
            for x,y in zip(a['decisions'],b['decisions'],strict=True):
                assert x['state']==y['state']
                if x['reply']!=y['reply']:
                    assert y['secure_regain_pass']['original']==x['reply']
                    break
            else:assert a['score']==b['score']
            for k,g in [('current',a),('outlet',b)]:
                counts=passing_stats(g)
                totals[k].update(own_half_losses=loss_count(g),passes=counts['attempts'],completed=counts['completed'])
            pairs.append(dict(seed=seed,current=a['score'],outlet=b['score']))
    scores={k:score_totals([r[k] for r in pairs]) for k in ('current','outlet')}
    result=dict(totals=scores,passing=totals,pairs=pairs,offered=offered,changed=changed,actions=actions,
        passed=bool(changed and qualifies(*scores.values())),
        intervals=differences([dict(current=r['current'],early_pass=r['outlet']) for r in pairs]))
    frozen_json(OUT/(stage+'.json'),result)
    print(stage,scores,totals,result['passed'],flush=True)
    return result


def main():
    dest,cfg=prepare()
    wait(PROBE/'decision.json')
    if not read(PROBE/'decision.json')['qualified']:
        frozen_json(OUT/'decision.json',dict(played=False,promoted=False,reason='Fresh independent fifteen-second replay outcomes did not qualify.'))
        print('Full-game trial not selected.',flush=True)
        return
    results={}
    for stage in ('screen','confirmation'):
        results[stage]=compare(stage,cfg,dest)
        if not results[stage]['passed']:break
    ok=len(results)==2 and all(r['passed'] for r in results.values())
    report=dict(played=True,promoted=ok,stages={k:r['totals'] for k,r in results.items()})
    frozen_json(OUT/'decision.json',report)
    ledger=read(LEDGER/'selection.json')
    if ok and (LEDGER/ledger['player']).resolve()==CURRENT.resolve():
        ledger.update(selected='Play a ground outlet after settling a pressured regain',player=str(dest.relative_to(LEDGER)),
            prior_player=str(CURRENT.relative_to(LEDGER)),feature_sha256=file_hash(dest/'features.json'),
            paired_report=str((OUT/'decision.json').relative_to(LEDGER)),
            reason='Improved defensive full-match outcomes and preserved wins and goal difference on each of two fresh paired groups of forty hard opponents.')
    ledger['latest_five_tick_outlet']=str((OUT/'decision.json').relative_to(LEDGER))
    save(LEDGER/'selection.json',ledger)
    print(report,flush=True)


if __name__=='__main__':main()
