"""Learn which defensive button beats another even when the original policy rarely chose it."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from time import sleep

from box_entry_footwork_context import SYSTEM
from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache
from hard_evals import CACHE,check,read,signature
from match_store import save
from qualify_inkling import ROOT
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE
from sampling_protocol import MENU_SUFFIX
from train_box_entry_footwork import BASE,OUT as FIRST,counts,examples,improves,utility


OUT=NATIVE/"inkling-action-pairs"


def pair_weights(rewards):
    import torch
    levels,n=torch.unique(rewards,return_counts=True)
    m=torch.zeros((len(rewards),len(rewards)))
    for i,high in enumerate(levels):
        for j,low in enumerate(levels[:i]):
            # Each pair of measured return levels gets its own vote even if many buttons tie.
            m+=(rewards[:,None]==high)*(rewards[None,:]==low)*(high-low)/(n[i]*n[j])
    if m.sum()>0:
        m=m/m.sum()*(levels[-1]-levels[0])
    return m


def pair_loss(batch,logprobs):
    import torch
    losses=[]
    for item,seq in zip(batch,logprobs,strict=True):
        z=seq[-1]
        w=pair_weights(item.loss_fn_inputs["rewards"].to_torch()).to(z.device)
        prior=item.loss_fn_inputs["reference"].to_torch().to(z.device)
        lp=torch.log_softmax(z/1.7,dim=-1)
        preference=(w*torch.nn.functional.softplus(-(z[:,None]-z[None,:]))).sum()
        losses.append(preference+.035*(lp.exp()*(lp-prior)).sum())
    value=torch.stack(losses).mean()
    return value,{"regularized_pair_loss":float(value.detach())}


def fit(train,tune):
    import tinker
    import torch
    from dotenv import load_dotenv
    from tml_renderers import renderers
    from train_action_rank import action_targets
    from train_hard_defense_rl import batch_lp
    load_dotenv(ROOT/".env")
    renderer=renderers.Inkling2(effort=0.)
    def encode(r):
        prompt,targets=action_targets(renderer,SYSTEM.removesuffix(MENU_SUFFIX),r["text"],r["keys"])
        return tinker.Datum(model_input=prompt,loss_fn_inputs=dict(target_tokens=targets,
            weights=torch.zeros_like(targets,dtype=torch.float32),
            rewards=torch.tensor([utility(r["outcomes"][k]) for k in r["keys"]],dtype=torch.float32)))
    fitset=[encode(r) for r in train if len({utility(z) for z in r["outcomes"].values()})>1]
    check(len(fitset)==read(FIRST/"training-counts.json")["informative"],"Different training positions")
    tuneset=list(map(encode,tune))
    results=[]
    with tinker.ServiceClient() as service:
        client=service.create_training_client_from_state((BASE/"training-checkpoint.txt").read_text().strip()).result()
        ref=batch_lp(client,fitset)
        fitset=[tinker.Datum(model_input=d.model_input,loss_fn_inputs=dict(d.loss_fn_inputs,
                reference=torch.log_softmax(lp/1.7,dim=-1))) for d,lp in zip(fitset,ref,strict=True)]
        baseline=read(FIRST/"training-counts.json")["initial_tuning"]
        for epoch in (1,2):
            checkpoint=OUT/f"epoch-{epoch}.json"
            if checkpoint.exists():
                record=read(checkpoint)
                client=service.create_training_client_from_state(record["training"]).result()
            else:
                order=fitset.copy()
                Random(51723+epoch).shuffle(order)
                for j in range(0,len(order),16):
                    grad=client.forward_backward_custom(order[j:j+16],pair_loss)
                    step=client.optim_step(tinker.AdamParams(learning_rate=.00008))
                    grad.result()
                    step.result()
                lp=batch_lp(client,tuneset)
                metrics=counts(tune,[r["keys"][int(v.argmax())] for r,v in zip(tune,lp,strict=True)])
                name=f"box-entry-measured-pairs-{epoch}"
                record=dict(epoch=epoch,tune=metrics,training=client.save_state(name,ttl_seconds=7*86400).result().path,
                            sampler=client.save_weights_for_sampler(name,ttl_seconds=7*86400).result().path)
                frozen_json(checkpoint,record)
                print("Pair ranking epoch",epoch,metrics,flush=True)
            results.append(record)
    def rank(r):
        z=r["tune"]
        return (improves(z,baseline),-z["ga"],z["gf"],-z["penalties"],z["regains"],-r["epoch"])
    frozen_json(OUT/"selection.json",max(results,key=rank))


def main():
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),return_trial=signature(FIRST/"design.json"),
        method="If expected-return training fails to improve on the original weights on 20 tuning fixtures, test a "
        "pairwise logistic ranking loss on exactly the same 80 training fixtures and measured native actions. "
        "Give tied actions equal shares of their outcome group's weight. Weight a preference by its measured return "
        "difference. Keep the reward, two epochs, learning rate, batch order, KL anchor, context, initial checkpoint "
        "and tuning selection criteria fixed. Grade the served specialist against the original menu, expected-return "
        "training and incumbent on 40 public and 60 separate Hard fixtures before full matches."))
    while not (FIRST/"selection.json").exists():
        sleep(4)
    if read(FIRST/"selection.json")["improved_on_tuning"]:
        save(OUT/"decision.json",dict(advance=False,reason="Expected-return training improved on tuning; continue its evaluation"))
        return
    if not (OUT/"selection.json").exists():
        fit(examples("train",groups["train"]),examples("tune",groups["tune"]))
    selection=read(OUT/"selection.json")
    passed=True
    for group in ("public","archived"):
        while not (FIRST/(group+"-result.json")).exists():
            sleep(4)
        rows=examples(group,groups[group])
        dest=OUT/(group+"-choices.json")
        if not dest.exists():
            db=DecisionCache(CACHE,SYSTEM,selection["sampler"])
            try:
                with ThreadPoolExecutor(3) as pool:
                    keys=list(pool.map(lambda r:db.choose(r["text"]),rows))
            finally:
                db.db.close()
            save(dest,[dict(seed=r["seed"],tick=r["tick"],key=k) for r,k in zip(rows,keys,strict=True)])
        picks=read(dest)
        check([(p["seed"],p["tick"]) for p in picks]==[(r["seed"],r["tick"]) for r in rows],"Different held positions")
        metrics=counts(rows,[p["key"] for p in picks])
        earlier=read(FIRST/(group+"-result.json"))["results"]
        plain=read(FIRST/(group+"-plain-choices.json"))
        changed=sum(p["key"]!=q["key"] for p,q in zip(picks,plain,strict=True))
        passed_group=metrics["changed"]>=3 and changed>=3 and all(improves(metrics,earlier[k]) for k in ("plain","incumbent"))
        passed &= passed_group
        save(OUT/(group+"-result.json"),dict(pairs=metrics,comparisons=earlier,different_from_plain=changed,passed=passed_group))
        print(group,metrics,passed_group,flush=True)
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    main()
