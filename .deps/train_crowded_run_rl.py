"""Optimize the hosted Inkling adapter against returns from two reactive 30-second branches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import json

from dotenv import load_dotenv
import tinker
import torch
from tml_renderers import renderers

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from crowded_regain import compared_runs,warning
from evaluate_inkling import DecisionCache
from fit_crowded_regain_warning import OUT as STUDY, fixtures
from learn_crowded_movement import OUT as FORKS
from match_store import load_match,save
from sampling_protocol import MENU_SUFFIX
from score_crowded_run_prompt import OUT as RANK
from train_action_rank import action_targets
from train_hard_defense_rl import TEMPERATURE,batch_lp,loss

OUT=RANK/"return-trained-adapter"
BASE=ROOT/"runs/tinker-imitation/concession-risk/pass-length/adapter"


def data(group):
    sources=fixtures();ps={"train":sources["train"][:60],"tune":sources["train"][60:90],"held":sources["held"][40:]}[group]
    model=json.loads((STUDY/"warning.json").read_text());items=[]
    for p in ps:
        assert (p.parent/"sampler-checkpoint.txt").read_bytes()==(BASE/"sampler-checkpoint.txt").read_bytes()
        g=load_match(p);rows=g["decisions"]
        forks=json.loads((FORKS/group/p.name.replace("match-","seed-")).read_text())["records"]
        targets={} if group=="held" else {r["tick"]:r for r in json.loads((FORKS/"targets"/group/p.name).read_text())}
        for r in forks:
            t=r["tick"];s=rows[t]["state"]
            f=warning(s,model);assert f
            text=compared_runs(s,f,r["usual"],r["inside"])
            rewards=[]
            for name in ("usual","inside"):
                a=r["arms"][name];margin=a["gf"]-a["ga"]
                boot=targets[t]["bootstrap"][name] if targets else margin
                rewards.append(.75*margin+.25*boot+.05*a["secure"])
            items.append(dict(seed=g["seed"],tick=t,keys=[r["usual"],r["inside"]],arms=r["arms"],
                              text=text,rewards=rewards))
    return items


def encode(r,renderer,system):
    prompt,targets=action_targets(renderer,system.removesuffix(MENU_SUFFIX),r["text"],r["keys"])
    return tinker.Datum(model_input=prompt,loss_fn_inputs=dict(target_tokens=targets,
        weights=torch.zeros_like(targets,dtype=torch.float32),rewards=torch.tensor(r["rewards"],dtype=torch.float32)))


def summarize(rows,decisions):
    sums=Counter();values=0.
    for r,alt in zip(rows,decisions,strict=True):
        a=r["arms"]["inside" if alt else "usual"]
        sums.update(gf=a["gf"],ga=a["ga"],secure=a["secure"],outlet=a["outlet"],turns=int(alt))
        values+=r["rewards"][int(alt)]
    return dict(n=len(rows),**sums,return_sum=round(values,6))


def train(system):
    train=data("train");val=data("tune")
    useful=[r for r in train if abs(r["rewards"][0]-r["rewards"][1])>=.02]
    renderer=renderers.Inkling2(effort=0.0);train_set=[encode(r,renderer,system) for r in useful]
    val_set=[encode(r,renderer,system) for r in val]
    assert useful and val
    with tinker.ServiceClient() as service:
        client=service.create_training_client_from_state((BASE/"training-checkpoint.txt").read_text().strip()).result()
        prior=batch_lp(client,train_set)
        training=[tinker.Datum(model_input=d.model_input,loss_fn_inputs=dict(d.loss_fn_inputs,
                    reference=torch.log_softmax(scores/TEMPERATURE,dim=-1)))
                  for d,scores in zip(train_set,prior,strict=True)]
        def validate():
            logits=batch_lp(client,val_set)
            return summarize(val,[int(x.argmax()) for x in logits])
        metrics=dict(train=len(train),informative_training=len(useful),tune=len(val),initial=validate(),epochs=[])
        save(OUT/"learning.json",metrics)
        rng=Random(85043);best=None;best_paths=None
        for epoch in (1,2):
            batch=list(training);rng.shuffle(batch)
            for start in range(0,len(batch),20):
                backward=client.forward_backward_custom(batch[start:start+20],loss)
                step=client.optim_step(tinker.AdamParams(learning_rate=.00008))
                backward.result();step.result()
            result=validate();metrics["epochs"].append(result)
            rank=(result["gf"]-result["ga"],-result["ga"],result["return_sum"])
            if best is None or rank>best:
                tag=f"crowded-run-goal-return-{epoch}"
                best_paths=(client.save_state(tag,ttl_seconds=7*86400).result().path,
                            client.save_weights_for_sampler(tag,ttl_seconds=7*86400).result().path)
                best=rank;metrics["selected_epoch"]=epoch
            save(OUT/"learning.json",metrics);print("Epoch",epoch,result,flush=True)
        for name,path in zip(("training-checkpoint.txt","sampler-checkpoint.txt"),best_paths,strict=True):
            tmp=OUT/(name+".partial");tmp.write_text(path+"\n");tmp.replace(OUT/name)


def held(system):
    items=data("held")
    original={(int(f.stem[6:]),r["tick"]):r["reply"] for f in (RANK/"held").glob("match*.json") for r in json.loads(f.read_text())}
    base=[original[r["seed"],r["tick"]]==r["keys"][1] for r in items]
    cache=DecisionCache(CACHE,"",(OUT/"sampler-checkpoint.txt").read_text().strip())
    def choose(r):
        key=cache.choose(r["text"],system);assert key in r["keys"]
        return r["keys"].index(key)
    try:
        with ThreadPoolExecutor(6) as pool:trained=list(pool.map(choose,items))
    finally:cache.db.close()
    a=summarize(items,base);b=summarize(items,trained);old=summarize(items,[0]*len(items))
    actual=json.loads((RANK/"decision.json").read_text())["held"]["hosted"]
    assert (a["gf"],a["ga"],a["secure"])==(actual["gf"],actual["ga"],actual["secure"])
    changed=sum(x!=y for x,y in zip(base,trained,strict=True))
    passed=bool(changed>=5 and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>a["gf"]-a["ga"] and
                b["gf"]-b["ga"]>old["gf"]-old["ga"])
    report=dict(ordinary=old,same_prompt=a,trained=b,changed=changed,passed=passed)
    save(OUT/"held-served.json",report);print("Held served Inkling decisions",json.dumps(report),flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    system=json.loads((RANK/"design.json").read_text())["system"]
    frozen_json(OUT/"design.json",dict(train_matches=60,tune_matches=30,held_matches=40,system=system,
        reward="75% realized 30-second goal difference plus 25% net goals at 15 seconds plus predicted next-15-second goal difference (inside that 25% term), with 0.05 for a secure recovery. Both branches react independently after the first button.",
        method="Start from the incumbent's weights. Optimize the exact two-action expected reward with a KL penalty of 0.035 versus the starting logits, temperature 1.7. Two epochs at learning rate 0.00008, batch size 20. Select checkpoint on tuning goal difference, then fewer concessions. Compare actual hosted one-token replies on the held 40 fixtures with the identical untreated prompt and incumbent. Require at least five changed choices, higher held goal difference, and no extra concessions against the identical prompt before full-match tests."))
    load_dotenv(ROOT/".env")
    if not all((OUT/n).is_file() for n in ("training-checkpoint.txt","sampler-checkpoint.txt")):train(system)
    if not (OUT/"held-served.json").exists():held(system)


if __name__=="__main__":main()
