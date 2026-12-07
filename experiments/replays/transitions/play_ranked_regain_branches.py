"""Let hosted Inkling choose a ranked outlet and react independently after each branch."""
from pathlib import Path
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from play_crowded_warning import read
from probe_incoming_receiver_policy import engine
from rank_settled_regain import DEST as RANK
from settled_regain_outlet import SYSTEM,offer
from study_second_defender import BASE,files

OUT=RANK/'hosted-counterfactuals'


def main():
    OUT.mkdir(exist_ok=True)
    selected={k:sorted(v,key=lambda p:int(p.stem[6:]))[::2] for k,v in files().items() if k!='train'}
    assert all(len(v)==20 for v in selected.values())
    frozen_json(OUT/'design.json',dict(fixtures={k:[p.name for p in v] for k,v in selected.items()},
         prerequisite='Lower five-second losses, at least as many teammate receptions, no extra goals against and higher utility in both independent forty-fixture physical screens.',
         method='After passing both physical screens, let the hosted player choose the original button or the ranked alternative at up to three nonoverlapping positions per game. Compare the ordinary player to the new choice with both policies reacting on their own fifteen-second trajectory. Record actual five-second losses, teammate outlets and advance. Require at least five changed buttons, fewer own-half losses, no fewer outlets, no extra goals against and no lower goal difference in each cohort to test from kickoff.'))
    for k in selected:
        wait(RANK/(k+'.json'))
    if not all(read(RANK/(k+'.json'))['qualified'] for k in selected):
        frozen_json(OUT/'decision.json',dict(qualified_for_full_matches=False,played=False,reason='Physical screen did not qualify on both independent groups.'))
        print('Physical screens decided against a hosted trial.',flush=True)
        return
    model=read(RANK/'model.json')
    model['receiver_heads']=read(BASE/'receiver-at-contact/model.json')['teammate']['heads']
    frozen_json(OUT/'serving-model.json',model)
    folder=next(iter(selected.values()))[0].parent
    cache=DecisionCache(CACHE,'',(folder/'sampler-checkpoint.txt').read_text().strip())
    cfg=read(folder/'features.json')['passing_target_comparison']
    for name in ('hard_defense_rl','receipt_outlet'):
        if cp:=cfg.get(name,{}).get('sampler'):
            system=cfg[name+'_system'];cache.specialists[system]=DecisionCache(CACHE,system,cp)
    results={}
    try:
        for stage,paths in selected.items():
            rs=collect(paths,stage,cache,OUT,__file__)
            totals={arm:{k:sum(r['arms'][arm][k] for r in rs) for k in ('own_half_loss','outlet','advanced','gf','ga')}
                    for arm in ('current','read')}
            changes=sum(r['chosen']!=r['tag']['original'] for r in rs)
            a,b=totals.values()
            ok=(changes>=5 and b['own_half_loss']<a['own_half_loss'] and b['outlet']>=a['outlet']
                and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga'])
            results[stage]=dict(positions=len(rs),changed=changes,totals=totals,qualified=ok)
            frozen_json(OUT/(stage+'.json'),results[stage])
            print(stage,results[stage],flush=True)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
    frozen_json(OUT/'decision.json',dict(qualified_for_full_matches=all(r['qualified'] for r in results.values()),played=True,results=results))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,system_prompt=SYSTEM,offer_fn=offer,model_path=OUT/'serving-model.json',
               observe_possession=True,observe_progress=True,possession_ticks=50,before_first_concession=False)
    else:
        main()
