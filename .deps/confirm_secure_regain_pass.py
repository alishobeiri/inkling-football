"""Test secure-outlet estimates on independently reacting Inkling in forty new hard fixtures."""
from pathlib import Path
import sys
from collections import Counter

from bootstrap_support_role import wait
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from play_crowded_warning import read
from probe_incoming_receiver_policy import engine
from settled_regain_outlet import SYSTEM,offer
from train_secure_regain_pass import OUT as LEARN
from study_second_defender import OUT as STUDY

OUT=LEARN/'fresh-hosted'
SOURCE=STUDY/'narrow-lead-independent'


def summary(rows):
    totals={name:Counter() for name in ('current','read')}
    for r in rows:
        for name in totals:
            a=r['arms'][name]
            totals[name].update({k:a[k] for k in ('own_half_loss','outlet','advanced','gf','ga')})
            totals[name]['safe_outlet']+=a['outlet'] and not a['own_half_loss']
    return dict(positions=len(rows),changed=sum(r['chosen']!=r['tag']['original'] for r in rows),totals=totals)


def main():
    OUT.mkdir(exist_ok=True)
    cohorts=read(SOURCE/'design.json')['first']
    frozen_json(OUT/'design.json',dict(cohorts=cohorts,system=SYSTEM,
        method='Use forty hard seeds never used to train or diagnose the outlet head. From verified ordinary matches, sample up to three separated openings per game where the estimated probability of a teammate outlet without a subsequent loss improves and turnover risk does not increase. Hosted Inkling chooses one displayed button, then each continuation independently reacts for fifteen seconds. Verify both native paths. Count the next five seconds for an outlet with no own-half loss, advancement, and own-half loss. Require at least twelve changed choices, more safe outlets, no additional own-half turnovers or goals conceded, and preserved goal difference pooled. Safe outlets must not decrease in either twenty before proceeding to a full-match trial.'))
    wait(LEARN/'model.json')
    all_rows=[];groups={}
    for i,seeds in enumerate(cohorts,1):
        group='set-'+str(i);folder=SOURCE/f'first-{i}'/'current'
        wait(folder/'verified-decisions.json')
        assert set(seeds)=={r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001}
        paths=[folder/f'match-{seed}.json' for seed in seeds]
        cache=DecisionCache(CACHE,'',(folder/'sampler-checkpoint.txt').read_text().strip())
        cfg=read(folder/'features.json')['passing_target_comparison']
        for name in ('hard_defense_rl','receipt_outlet'):
            if cp:=cfg.get(name,{}).get('sampler'):
                system=cfg[name+'_system'];cache.specialists[system]=DecisionCache(CACHE,system,cp)
        try:
            rows=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():c.db.close()
        all_rows.extend(rows);groups[group]=summary(rows)
        frozen_json(OUT/(group+'.json'),groups[group])
        print(group,groups[group],flush=True)
    total=summary(all_rows);a,b=total['totals'].values()
    passes=(total['changed']>=12 and b['safe_outlet']>a['safe_outlet'] and b['own_half_loss']<=a['own_half_loss']
            and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga']
            and all(g['totals']['read']['safe_outlet']>=g['totals']['current']['safe_outlet'] for g in groups.values()))
    frozen_json(OUT/'decision.json',dict(qualified=passes,pooled=total,groups=groups))
    print('Fresh secure outlet comparison',total,passes,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,system_prompt=SYSTEM,offer_fn=offer,model_path=LEARN/'model.json',
               observe_possession=True,observe_progress=True,possession_ticks=50,before_first_concession=False)
    else:main()
