"""Update the fixed-order Inkling model from measured goal differences, anchoring ordinary play."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import random
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_risk_choices import BASE,CACHE,compare,read_cases
from evaluate_inkling import DecisionCache,SCENARIO
from match_store import save
from player_context import ACTION_KEYS,system_prompt

OUT=BASE/"scoreboard-update"
BRANCH=BASE/"scoreboard-branches"


def preference(c):
    a,b=c["pair"];x,y=[c["outcomes"][k] for k in (a,b)]
    gf=x["near"][0]-y["near"][0];ga=x["near"][1]-y["near"][1]
    if not (gf or ga) or gf*ga>0:
        return None
    short=gf-ga
    terminal=(x["final"][0]-x["final"][1])-(y["final"][0]-y["final"][1])
    if short*terminal<0:
        return None
    return (a,b) if short>0 else (b,a)


def wait_for(paths):
    due=time.monotonic()+10800
    while not all(p.is_file() for p in paths):
        if time.monotonic()>due:raise TimeoutError("The prerequisite replays are incomplete")
        time.sleep(3)


def train(rows,system):
    import torch,tinker
    from tml_renderers import renderers
    from train_action_rank import action_targets
    client=tinker.ServiceClient().create_training_client_from_state((BASE/"training-checkpoint.txt").read_text().strip()).result()
    renderer=renderers.Inkling2(effort=0.0)
    # Multiple snapshots can precede the same goal. Give each such time window one vote in total.
    groups=Counter((r["seed"],r["frame"]//180) for r in rows)
    rng=random.Random(98951)
    dist=json.loads((BASE/"distributions.json").read_text())["train"]
    anchor=rng.choices(list(dist),weights=[sum(d.values())**.7 for d in dist.values()],k=max(48,len(rows)*3))
    inputs={}
    for text in sorted({r["prompt"] for r in rows}|set(anchor)):
        prompt,tokens=action_targets(renderer,system,text,ACTION_KEYS)
        inputs[text]=tinker.Datum(model_input=prompt,loss_fn_inputs=dict(target_tokens=tokens,
                             weights=torch.zeros_like(tokens,dtype=torch.float32)))
    initial={}
    texts=list(inputs)
    for i in range(0,len(texts),32):
        chunk=texts[i:i+32]
        res=client.forward([inputs[t] for t in chunk],"cross_entropy").result()
        for t,out in zip(chunk,res.loss_fn_outputs,strict=True):
            initial[t]=(out["logprobs"].to_torch()[-1]/1.5).softmax(-1)
    def datum(text,pair=None,strength=0.):
        raw=inputs[text]
        a,b=[ACTION_KEYS.index(k) for k in pair] if pair else (0,0)
        return tinker.Datum(model_input=raw.model_input,loss_fn_inputs=dict(**raw.loss_fn_inputs,
            anchor=initial[text],choice=torch.tensor([a,b]),strength=torch.tensor([strength],dtype=torch.float32)))
    def objective(batch,logprobs):
        total=[]
        for d,lp in zip(batch,logprobs,strict=True):
            z=lp[-1];f=d.loss_fn_inputs;a,b=f["choice"].to_torch().tolist()
            reference=f["anchor"].to_torch()
            kl=torch.nn.functional.kl_div((z/1.5).log_softmax(-1),reference,reduction="sum")*2.25
            pair=torch.nn.functional.softplus(z[b]-z[a])
            total.append(kl+f["strength"].to_torch()[0]*pair)
        loss=torch.stack(total).mean()
        return loss,{"regularized_loss":float(loss.detach())}
    data=[datum(r["prompt"],preference(r),1/groups[(r["seed"],r["frame"]//180)]) for r in rows]
    ordinary=[datum(t) for t in anchor]
    for epoch in range(3):
        order=list(data);rng.shuffle(order)
        for i in range(0,len(order),8):
            prefs=order[i:i+8];group=prefs+rng.sample(ordinary,len(prefs))
            fw=client.forward_backward_custom(group,objective)
            opt=client.optim_step(tinker.AdamParams(learning_rate=.00006))
            fw.result();opt.result()
        print("Completed native-outcome epoch",epoch+1,flush=True)
    for kind,result in (("training",client.save_state("defensive-outcomes",ttl_seconds=604800).result()),
                        ("sampler",client.save_weights_for_sampler("defensive-outcomes",ttl_seconds=604800).result())):
        (OUT/f"{kind}-checkpoint.txt").write_text(result.path+"\n")


def assess(system):
    for src,name,seeds in ((BRANCH,"goal_enriched",list(range(7121,7181))),
                           (BASE/"clock-sampled-branches","sampled_by_clock",list(range(7201,7261)))):
        wait_for([src/f"seed-{s}.json" for s in seeds])
        cases=read_cases(src,seeds);texts=sorted({r["prompt"] for r in cases})
        choices={"usual":None}
        for mode,path in (("before",BASE),("after",OUT)):
            cache=DecisionCache(CACHE,system,(path/"sampler-checkpoint.txt").read_text().strip())
            try:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    choices[mode]=dict(zip(texts,pool.map(cache.choose,texts),strict=True))
            finally:cache.db.close()
        results=compare(cases,choices)
        save(OUT/f"{name}.json",dict(positions=len(cases),seeds=seeds,counts=results,choices=choices))
        print(name,results,flush=True)


if __name__=="__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    seeds=list(range(7001,7121))
    save(OUT/"design.json",dict(training=seeds,epochs=3,lr=.00006,
        target="Prefer the actual button that reduces conceded goals or increases scored goals within 18 simulated seconds, without worsening the other local metric or reversing full-time goal margin. Each time window gets one vote. Keep the original model's legal-key probabilities on ordinary play. Assess actual hosted choices separately on two held-out sets, including 60 games sampled without knowledge of later goals."))
    wait_for([BRANCH/f"seed-{s}.json" for s in seeds]+[BASE/"training-checkpoint.txt"])
    rows=read_cases(BRANCH,seeds);ranked=[r for r in rows if preference(r)]
    assert ranked and not set(seeds).intersection(range(7121,7181))
    save(OUT/"training-audit.json",dict(positions=len(rows),strict=len(ranked),distinct_prompts=len({r["prompt"] for r in ranked}),
        distinct_games=len({r["seed"] for r in ranked}),target_pairs=Counter(">".join(preference(r)) for r in ranked)))
    for name in ("features.json","tactics.txt"):shutil.copyfile(BASE/name,OUT/name)
    system=system_prompt(12,SCENARIO,1,(BASE/"tactics.txt").read_text().strip())
    if not (OUT/"sampler-checkpoint.txt").exists():
        train(ranked,system)
    assess(system)
