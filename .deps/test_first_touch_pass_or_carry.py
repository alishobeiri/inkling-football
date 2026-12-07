"""Compare the passing lane with a forward carrying lane at the first controlled defensive regain."""
from collections import Counter
from pathlib import Path
import sys

from first_touch_lanes import offer
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from confirm_secure_regain_pass import summary
from evaluate_inkling import DecisionCache
from match_store import save
from play_crowded_warning import read
from play_secure_regain_matches import OUT as FIXTURES
from probe_incoming_receiver_policy import engine
from sampling_protocol import MENU_SUFFIX
from study_second_defender import OUT as STUDY

OUT = STUDY/'after-winning-the-tackle/first-touch-pass-or-carry'
SYSTEM = ('You control @, attacking right. On this first touch after a tackle, compare turning into a forward lane '
          'with passing in the current heading. Carry when you can escape and advance. If a rival can close it, '
          'look for an onside teammate with time to receive. Distances are estimates. Choose one button.'+MENU_SUFFIX)


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(FIXTURES/'design.json')['screen']
    frozen_json(OUT/'design.json',dict(seeds=groups,system=SYSTEM,
        method='From the verified ordinary player in the latest forty hard matches, sample at most three separated first controlled own-half regains per fixture. Require a nearby opponent, a valid forward carry, and an onside projected ground receiver with some space. Compare the incumbent with a one-time Inkling decision showing both carrying and passing distances. Both players react independently for fifteen seconds. Measure eight-metre advancement, outlets and own-half losses in five seconds. To justify a full-match test require at least twelve changes, more eight-metre advances, fewer own-half turnovers, no fewer safe outlets, no extra goals conceded and at least as good goal difference, with no cohort losing ground on both advancement and turnovers.'))
    groups_data={}
    all_rows=[]
    for idx,seeds in enumerate(groups,1):
        folder=FIXTURES/f'screen-{idx}'/'current'
        verified=read(folder/'verified-decisions.json')
        assert sorted(r['seed'] for r in verified if r['verified_decisions']==3001)==seeds
        features=read(folder/'features.json')
        cache=DecisionCache(CACHE,'',(folder/'sampler-checkpoint.txt').read_text().strip())
        cfg=features['passing_target_comparison']
        try:
            for name in ('hard_defense_rl','receipt_outlet'):
                cp=cfg.get(name,{}).get('sampler')
                if cp:
                    sysmsg=cfg[name+'_system']
                    cache.specialists[sysmsg]=DecisionCache(CACHE,sysmsg,cp)
            group=f'group-{idx}'
            rs=collect([folder/f'match-{s}.json' for s in seeds],group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for participant in cache.specialists.values():participant.db.close()
        all_rows.extend(rs)
        groups_data[group]=summary(rs)
        save(OUT/(group+'.json'),groups_data[group])
        print(group,groups_data[group],flush=True)
    total=summary(all_rows)
    a,b=total['totals'].values()
    def at_least_one_metric(group):
        u,v=group['totals'].values()
        return v['advanced']>=u['advanced'] or v['own_half_loss']<=u['own_half_loss']
    ok=(total['changed']>=12 and b['advanced']>a['advanced'] and b['own_half_loss']<a['own_half_loss']
        and b['safe_outlet']>=a['safe_outlet'] and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga']
        and all(at_least_one_metric(g) for g in groups_data.values()))
    choices=Counter('run' if r['chosen']==r['tag']['run'] else 'pass' if r['chosen']==r['tag']['ground'] else 'other'
                    for r in all_rows)
    save(OUT/'decision.json',dict(qualified=ok,pooled=total,groups=groups_data,choices=choices))
    print(total,choices,ok,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,system_prompt=SYSTEM,offer_fn=offer,model_path=OUT/'design.json',
               observe_possession=True,observe_progress=True,possession_ticks=50,before_first_concession=False)
    else:
        main()
