"""Tune only the turnover specialist on measured same-state, closed-loop action returns."""
from math import ceil
from random import Random

from compare_clean_defenses import frozen_json
from first_defender_at_loss import menus
from hard_defense_rl import SYSTEM as DEFENSE
from match_store import load_match, save
from measure_first_defender_action_values import FRESH, MATCHES, OUT as BUTTONS
from play_crowded_warning import read
from qualify_inkling import ROOT, file_hash
from replay_first_defender_at_loss import PROBE, FIRST, SECOND
from sampling_protocol import MENU_SUFFIX
from study_second_defender import LEDGER

OUT=BUTTONS/'trained-turnover-specialist'
SYSTEM=DEFENSE.removesuffix(MENU_SUFFIX)+' This is the first defensive action after our turnover.'+MENU_SUFFIX
EPOCHS=2
BATCH=12
RATE=.00006


def utility(v):
    return v['goals_for']-v['goals_against']+.12*v['stable_regain_by_8s']-.05*v['box_before_regain']


def records(group):
    if group in ('development','repeat'):
        source=FIRST if group=='development' else SECOND
        blocks=read(source/'design.json')['screen']
        folders=[source/f'screen-{i}'/'current' for i in range(1,len(blocks)+1)]
        branch=PROBE/group
        older=True
    else:
        blocks=read(BUTTONS/'design.json')[group]
        folders=[FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
                 for i in range(1,len(blocks)+1)]
        branch=BUTTONS/group
        older=False
    rs=[]
    for folder,seeds in zip(folders,blocks,strict=True):
        assert sorted(v['seed'] for v in read(folder/'verified-decisions.json') if v['verified_decisions']==3001)==seeds
        for seed in seeds:
            cases=read(branch/f'seed-{seed}.json')['records']
            if not cases:
                continue
            g=load_match(folder/f'match-{seed}.json')
            for c in cases:
                t=c['tick'];row=g['decisions'][t]
                original=row['reply'] if older else row['first_defender_at_loss']['original']
                text,_,tag=menus(g['decisions'],t,original)
                assert c['choices']['usual']==row['reply']
                assert set(c['arms'])<=set(tag['options'])
                if not older:
                    assert tag==row['first_defender_at_loss'] and set(c['arms'])==set(tag['options'])
                rs.append(dict(source=group,seed=seed,tick=t,text=text,available=tag['options'],
                    usual=c['choices']['usual'],outcomes={k:a['outcomes'] for k,a in c['arms'].items()}))
    return rs


def training_rows():
    rs=[r for source in ('development','repeat','screen') for r in records(source)]
    assert len({(r['seed'],r['tick']) for r in rs})==len(rs)
    return [r for r in rs if len({round(utility(v),5) for v in r['outcomes'].values()})>1],len(rs)


def train():
    import tinker
    import torch
    from dotenv import load_dotenv
    from tml_renderers import renderers
    from train_action_rank import action_targets
    from train_hard_defense_rl import batch_lp, loss, TEMPERATURE, KL

    OUT.mkdir(exist_ok=True)
    rows,total=training_rows()
    assert 30<=len(rows)<=120
    plan=read(BUTTONS/'design.json')
    training_seeds={r['seed'] for r in rows}
    assert not training_seeds.intersection(s for g in ('confirmation','fresh') for b in plan[g] for s in b)
    source=LEDGER/'adapter'
    base_sampler=(source/'sampler-checkpoint.txt').read_text().strip()
    assert base_sampler==read(MATCHES/'player/features.json')['passing_target_comparison']['hard_defense_rl']['sampler']
    frozen_json(OUT/'design.json',dict(start_sampler_sha256=file_hash(source/'sampler-checkpoint.txt'),
        system=SYSTEM,all_positions=total,informative_positions=len(rows),training_seeds=sorted(training_seeds),
        tune=plan['confirmation'],test=plan['fresh'],epochs=EPOCHS,batch=BATCH,learning_rate=RATE,
        temperature=TEMPERATURE,kl=KL,updates=EPOCHS*ceil(len(rows)/BATCH),method=(
        'Begin with the current defensive Inkling adapter. Use only observed actions, compare actions '
        'within an identical native state, and optimize expected eight-second reacting reward '
        '(goal difference + 0.12 stable regain - 0.05 danger-box entry) with a KL anchor. The '
        'two predecessor replay groups provide partial action comparisons; the development forty '
        'provide all displayed actions. Never assign an outcome to an untried button. Use two '
        'epochs only. On the second forty compare both served checkpoints with the frozen model '
        'on the same wording and the usual player. Choose an epoch only if it improves defense '
        'without harming goal difference relative to both; check again on the independent forty.')))
    frozen_json(OUT/'training-examples.json',rows)
    if (OUT/f'epoch-{EPOCHS}.json').is_file():
        return
    load_dotenv(ROOT/'.env')
    service=tinker.ServiceClient()
    training_cp=(source/'training-checkpoint.txt').read_text().strip()
    renderer=renderers.Inkling2(effort=0.0)
    items=[]
    for r in rows:
        keys=sorted(r['outcomes'])
        model,targets=action_targets(renderer,SYSTEM.removesuffix(MENU_SUFFIX),r['text'],keys)
        rewards=torch.tensor([utility(r['outcomes'][k]) for k in keys],dtype=torch.float32)
        items.append(tinker.Datum(model_input=model,loss_fn_inputs=dict(target_tokens=targets,
            weights=torch.zeros_like(targets,dtype=torch.float32),rewards=rewards)))
    client=service.create_training_client_from_state(training_cp).result()
    if not (OUT/'anchor.json').is_file():
        initial=batch_lp(client,items)
        save(OUT/'anchor.json',[torch.log_softmax(v/TEMPERATURE,dim=-1).tolist() for v in initial])
    anchor=read(OUT/'anchor.json')
    items=[tinker.Datum(model_input=d.model_input,loss_fn_inputs=dict(d.loss_fn_inputs,
           reference=torch.tensor(prior))) for d,prior in zip(items,anchor,strict=True)]
    for epoch in range(1,EPOCHS+1):
        path=OUT/f'epoch-{epoch}.json'
        if path.is_file():
            cp=read(path)['training']
            client=service.create_training_client_from_state(cp).result()
            continue
        order=list(items)
        Random(92719+epoch).shuffle(order)
        for j in range(0,len(order),BATCH):
            grad=client.forward_backward_custom(order[j:j+BATCH],loss)
            step=client.optim_step(tinker.AdamParams(learning_rate=RATE))
            grad.result();step.result()
        label=f'turnover-reactive-returns-{epoch}'
        state=client.save_state(label,ttl_seconds=7*24*3600).result()
        sampler=client.save_weights_for_sampler(label,ttl_seconds=7*24*3600).result()
        frozen_json(path,dict(training=state.path,sampler=sampler.path))
        print('Training epoch complete',epoch,'positions',len(order),'updates',ceil(len(order)/BATCH),flush=True)


if __name__=='__main__':
    train()
