"""Train a single-token Inkling defender on counterfactual five-second box-entry outcomes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from time import sleep

from box_entry_footwork_context import SYSTEM, menu
from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache
from hard_evals import CACHE, check, read, signature, verified_game
from match_store import save
from qualify_inkling import ROOT
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE
from sampling_protocol import MENU_SUFFIX


OUT = NATIVE/"inkling-returns"
BASE = ROOT/"runs/tinker-imitation/concession-risk/pass-length/adapter"
EPOCHS = 2


def utility(a):
    return (a["scored"]-1.5*a["conceded"]+.12*(a["regain"] is not None)
            -.35*(a["penalty"] and not a["conceded"]))


def examples(group,paths):
    result = []
    for path in paths:
        replay = read(NATIVE/group/path.name)
        check(replay["source"]==signature(path),"Changed replay source")
        if not replay["events"]:
            continue
        game = verified_game(path.parent,replay["seed"])
        for e in replay["events"]:
            row = game["decisions"][e["tick"]]
            text,codes = menu(row["state"],row["reply"])
            check(row["reply"]==e["usual"] and set(codes.values())==set(e["arms"]) and len(codes)==len(e["arms"]),
                  "Menu omits or duplicates a replayed action")
            result.append(dict(seed=game["seed"],tick=e["tick"],text=text,keys=sorted(codes),
                usual=next(k for k,v in codes.items() if v==e["usual"]),outcomes={k:e["arms"][v] for k,v in codes.items()}))
    return result


def counts(rows,picks):
    c=Counter()
    for r,k in zip(rows,picks,strict=True):
        a=r["outcomes"][k]
        c.update(cases=1,changed=int(k!=r["usual"]),ga=int(a["conceded"]),gf=int(a["scored"]),
                 regains=int(a["regain"] is not None),penalties=int(a["penalty"]))
    return dict(c)


def improves(candidate,base):
    return (candidate["ga"]<base["ga"] and candidate["gf"]>=base["gf"] and
            candidate["regains"]>=base["regains"] and candidate["penalties"]<=base["penalties"])


def train(fit_rows,tune):
    from dotenv import load_dotenv
    import tinker
    from tml_renderers import renderers
    import torch
    from train_action_rank import action_targets
    from train_hard_defense_rl import batch_lp, loss, TEMPERATURE
    load_dotenv(ROOT/".env")
    renderer=renderers.Inkling2(effort=0.)
    def datum(r):
        prompt,targets=action_targets(renderer,SYSTEM.removesuffix(MENU_SUFFIX),r["text"],r["keys"])
        return tinker.Datum(model_input=prompt,loss_fn_inputs=dict(target_tokens=targets,
            weights=torch.zeros_like(targets,dtype=torch.float32),
            rewards=torch.tensor([utility(r["outcomes"][k]) for k in r["keys"]],dtype=torch.float32)))
    informative=[r for r in fit_rows if len({utility(z) for z in r["outcomes"].values()})>1]
    check(bool(informative),"No defensive training choices change measured return")
    trainset=list(map(datum,informative))
    tuneset=list(map(datum,tune))
    with tinker.ServiceClient() as service:
        client=service.create_training_client_from_state((BASE/"training-checkpoint.txt").read_text().strip()).result()
        def evaluate():
            lp=batch_lp(client,tuneset)
            return counts(tune,[r["keys"][int(v.argmax())] for r,v in zip(tune,lp,strict=True)])
        original=evaluate()
        frozen_json(OUT/"training-counts.json",dict(all_entries=len(fit_rows),informative=len(informative),
                    fixtures_with_signal=len({r["seed"] for r in informative}),initial_tuning=original))
        logs=batch_lp(client,trainset)
        trainset=[tinker.Datum(model_input=d.model_input,loss_fn_inputs=dict(d.loss_fn_inputs,
                  reference=torch.log_softmax(lp/TEMPERATURE,dim=-1))) for d,lp in zip(trainset,logs,strict=True)]
        epochs=[]
        for epoch in range(1,EPOCHS+1):
            path=OUT/f"epoch-{epoch}.json"
            if path.exists():
                record=read(path)
                client=service.create_training_client_from_state(record["training"]).result()
            else:
                order=trainset.copy()
                Random(51723+epoch).shuffle(order)
                for j in range(0,len(order),16):
                    grad=client.forward_backward_custom(order[j:j+16],loss)
                    step=client.optim_step(tinker.AdamParams(learning_rate=.00008))
                    grad.result()
                    step.result()
                metrics=evaluate()
                label=f"box-entry-footwork-return-{epoch}"
                record=dict(epoch=epoch,tune=metrics,training=client.save_state(label,ttl_seconds=7*86400).result().path,
                            sampler=client.save_weights_for_sampler(label,ttl_seconds=7*86400).result().path)
                frozen_json(path,record)
                print("Epoch",epoch,"tuning",metrics,flush=True)
            epochs.append(record)
        def rank(record):
            z=record["tune"]
            return (improves(z,original),-z["ga"],z["gf"],-z["penalties"],z["regains"],-record["epoch"])
        choice=max(epochs,key=rank)
        frozen_json(OUT/"selection.json",dict(epoch=choice["epoch"],sampler=choice["sampler"],tuning=choice["tune"],
                    improved_on_tuning=improves(choice["tune"],original)))


def served(rows,group,name,model):
    dest=OUT/(group+"-"+name+"-choices.json")
    if dest.exists():
        saved=read(dest)
        check([(r["seed"],r["tick"]) for r in rows]==[(r["seed"],r["tick"]) for r in saved],"Changed evaluation entries")
        return [r["key"] for r in saved]
    db=DecisionCache(CACHE,SYSTEM,model)
    try:
        with ThreadPoolExecutor(3) as pool:
            keys=list(pool.map(lambda r:db.choose(r["text"]),rows))
    finally:
        db.db.close()
    save(dest,[dict(seed=r["seed"],tick=r["tick"],key=k) for r,k in zip(rows,keys,strict=True)])
    return keys


def wait_for(group,paths):
    while not all((NATIVE/group/path.name).is_file() for path in paths):
        sleep(4)


def main():
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    incumbent=(groups["public"][0].parent/"sampler-checkpoint.txt").read_text().strip()
    check(incumbent==(BASE/"sampler-checkpoint.txt").read_text().strip(),"Wrong initial Inkling checkpoint")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),context=signature(Path(menu.__code__.co_filename)),
        native=signature(NATIVE/"design.json"),source=signature(BASE/"training-checkpoint.txt"),system=SYSTEM,
        method="Start from Inkling's incumbent weights. Train on all informative entries from 80 training fixtures. "
        "Every displayed button has a measured same-state five-second outcome. Reward is goals for minus 1.5 times "
        "goals against, plus 0.12 for a secure regain and minus 0.35 for conceding a penalty without a goal inside "
        "the window. Two epochs, batch 16, learning rate 0.00008, temperature 1.7 and KL 0.035. Select one epoch "
        "on 20 separate tuning fixtures. On each subsequent group of 40 and 60 matches, compare the actual hosted "
        "frozen checkpoint with the untrained menu and incumbent. Require fewer concessions, preserved goals scored "
        "and regains, no additional penalties, and at least three different hosted choices before full matches."))
    if not (OUT/"selection.json").exists():
        for group in ("train","tune"):
            wait_for(group,groups[group])
        train(examples("train",groups["train"]),examples("tune",groups["tune"]))
    selected=read(OUT/"selection.json")
    passed=True
    for group in ("public","archived"):
        wait_for(group,groups[group])
        rows=examples(group,groups[group])
        baseline=[r["usual"] for r in rows]
        plain=served(rows,group,"plain",incumbent)
        learned=served(rows,group,"trained",selected["sampler"])
        results={k:counts(rows,v) for k,v in (("incumbent",baseline),("plain",plain),("trained",learned))}
        changes=sum(p!=k for p,k in zip(plain,learned,strict=True))
        passed_group=(changes>=3 and results["trained"]["changed"]>=3 and
                      all(improves(results["trained"],results[k]) for k in ("incumbent","plain")))
        save(OUT/(group+"-result.json"),dict(results=results,different_from_plain=changes,passed=passed_group))
        print(group,results,passed_group,flush=True)
        passed &= passed_group
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    main()
