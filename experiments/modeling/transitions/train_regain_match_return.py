"""Train Inkling on the final score from passing and carrying in the same game state."""
from random import Random
import numpy as np
import tinker
import torch
from dotenv import load_dotenv
from tml_renderers import renderers

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from finish_regain_pass_or_carry import OUT
from match_store import save
from play_counterattack_assignment import CURRENT
from play_crowded_warning import read
from rank_passes_at_full_time import outcomes,WEIGHTS
from regain_pass_or_carry import SYSTEM,context
from score_regain_match_policy import POLICY,HELD,assess,data,geometry,hosted,rank
from train_crowded_run_rl import BASE,encode
from train_hard_defense_rl import TEMPERATURE,batch_lp,loss

ADAPTER=OUT/'full-time-reward-adapter'


def items(rows,renderer):
    result=[]
    for r in rows:
        if not r['tag']:continue
        tag=r['tag'];keys=tag['options']
        rewards=[float(outcomes(r['scores'][k])@WEIGHTS) for k in keys]
        # Centered rewards retain which action wins the comparison; cap a single outlying fixture's influence.
        difference=max(-4.,min(4.,rewards[1]-rewards[0]))
        sample=dict(keys=keys,text=context(tag),rewards=[-difference/2,difference/2])
        result.append((r,encode(sample,renderer,SYSTEM),difference))
    return result


def train(fit_rows,tune):
    renderer=renderers.Inkling2(effort=0.)
    fitset=[t for t in items(fit_rows,renderer) if t[2]]
    tuning=items(tune,renderer)
    assert fitset and (BASE/'sampler-checkpoint.txt').read_bytes()==(CURRENT/'sampler-checkpoint.txt').read_bytes()
    log=dict(training_fixtures=len(fit_rows),informative=len(fitset),tuning_fixtures=len(tune),epochs=[])
    with tinker.ServiceClient() as service:
        client=service.create_training_client_from_state((BASE/'training-checkpoint.txt').read_text().strip()).result()
        trainset=[d for _,d,_ in fitset];initial=batch_lp(client,trainset)
        trainset=[tinker.Datum(model_input=d.model_input,loss_fn_inputs=dict(d.loss_fn_inputs,
             reference=torch.log_softmax(lp/TEMPERATURE,dim=-1))) for d,lp in zip(trainset,initial,strict=True)]
        def validate():
            logits=batch_lp(client,[d for _,d,_ in tuning])
            picks={r['seed']:None for r in tune if r['tag'] is None}
            for (r,_,_),lp in zip(tuning,logits,strict=True):
                picks[r['seed']]=r['tag']['options'][int(lp.argmax())]
            return assess(tune,picks)
        log['initial']=validate();best=None;rng=Random(79305)
        for epoch in range(1,4):
            order=trainset.copy();rng.shuffle(order)
            for i in range(0,len(order),16):
                fw=client.forward_backward_custom(order[i:i+16],loss)
                op=client.optim_step(tinker.AdamParams(learning_rate=.00008))
                fw.result();op.result()
            s=validate();log['epochs'].append(s)
            if best is None or rank(s)>best:
                best=rank(s);log['best_trained_epoch']=epoch
                name=f'regain-match-return-{epoch}'
                trainpath=client.save_state(name,ttl_seconds=7*86400).result().path
                servepath=client.save_weights_for_sampler(name,ttl_seconds=7*86400).result().path
            print('Epoch',epoch,s['policy'],flush=True)
        log['better_on_tuning']=bool(best>rank(log['initial']))
    save(ADAPTER/'learning.json',log)
    for name,value in [('training-checkpoint.txt',trainpath),('sampler-checkpoint.txt',servepath)]:
        tmp=ADAPTER/(name+'.partial');tmp.write_text(value+'\n');tmp.replace(ADAPTER/name)


def main():
    ADAPTER.mkdir(exist_ok=True)
    frozen_json(ADAPTER/'design.json',dict(training=['train','replayed'],tuning='separate',held=list(HELD),
        method='Train only the pass-versus-carry choice in Inkling. Optimize the expected two-button terminal simulator reward relative to the initial token distribution. Reward is goals for minus 1.5 times goals against plus 0.75 for winning and 1 for a clean win. Clip the paired advantage at four units. Three epochs of Adam, batch 16, learning rate 0.00008, temperature 1.7, KL weight 0.035. Select the best trained epoch by tuning outcomes. Require an improvement on the initial tuning rank, actual hosted changes relative to the initial prompt, and clean full-match qualification in each of the three held groups before promotion testing.'))
    wait(POLICY/'reserved-openings.json')
    if not (ADAPTER/'sampler-checkpoint.txt').exists():
        load_dotenv(ROOT/'.env');train(data('train')+data('replayed'),data('separate'))
    cache=DecisionCache(CACHE,'',(ADAPTER/'sampler-checkpoint.txt').read_text().strip())
    try:
        groups={}
        for g in HELD:
            rs=data(g);picks=hosted('trained-'+g,rs,cache);prior=geometry(g)
            score=assess(rs,picks);before=assess(rs,prior)
            score['different_from_base_menu']=sum(picks[k]!=prior[k] for k in picks)
            groups[g]=dict(trained=score,base_menu=before)
            frozen_json(ADAPTER/(g+'.json'),groups[g])
            print(g,score,flush=True)
        ok=read(ADAPTER/'learning.json')['better_on_tuning'] and all(
            r['trained']['qualified'] and r['trained']['different_from_base_menu'] and
            rank(r['trained'])>=rank(r['base_menu']) for r in groups.values())
        frozen_json(ADAPTER/'decision.json',dict(qualified=bool(ok),groups=groups))
    finally:cache.db.close()


if __name__=='__main__':
    main()
