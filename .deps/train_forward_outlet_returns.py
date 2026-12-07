"""Train a two-button Inkling policy on paired native simulator returns."""
from concurrent.futures import ThreadPoolExecutor
from random import Random

import tinker
import torch
from dotenv import load_dotenv
from tml_renderers import renderers

from audit_pre_receipt_motion import groups
from coach_forward_lofts import wording
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from evaluate_inkling import DecisionCache
from learn_forward_loft import OUT as STUDY
from match_store import load_match, save
from play_crowded_warning import read
from sampling_protocol import MENU_SUFFIX
from train_crowded_run_rl import BASE, encode
from train_hard_defense_rl import TEMPERATURE, batch_lp, loss

OUT = STUDY / "simulator-return-adapter"
SYSTEM = ("You control @ in your own half. Compare the projected carry route with the forward loft. "
          "Choose the button that gives our team the best chance of scoring and avoiding a concession." + MENU_SUFFIX)
KEYS = ["6", "h"]
METRICS = ["gf", "ga", "own_half_loss", "outlet", "advanced"]


def dataset(group, mode):
    examples = []
    for path in groups()[group]:
        assert (path.parent / "sampler-checkpoint.txt").read_bytes() == (BASE / "sampler-checkpoint.txt").read_bytes()
        rows = load_match(path)["decisions"]
        filename = path.name.replace("match-", "seed-")
        records = read(STUDY / (mode + "-replay") / (mode + "-" + group) / filename)["records"]
        for record in records:
            assert record["chosen"] == "h"
            arms = [record["arms"][name] for name in ("current", "read")]
            rewards = [a["gf"] - 1.5*a["ga"] - .20*a["own_half_loss"] + .15*a["advanced"] for a in arms]
            examples.append(dict(seed=int(path.stem[6:]), tick=record["tick"], keys=KEYS,
                                 text=wording(rows, record["tick"]), arms=arms, rewards=rewards))
    return examples


def summarize(rows, picks):
    arms = [r["arms"][i] for r,i in zip(rows, picks, strict=True)]
    return dict(n=len(arms), loft=sum(picks), carry=len(arms)-sum(picks),
                reward=round(sum(r["rewards"][i] for r,i in zip(rows,picks,strict=True)),4),
                **{k:sum(a[k] for a in arms) for k in METRICS})


def quality(m):
    return m["gf"]-m["ga"], -m["ga"], m["reward"]


def train(rows, tune):
    renderer = renderers.Inkling2(effort=0.0)
    useful = [r for r in rows if abs(r["rewards"][0]-r["rewards"][1]) > .001]
    train_set = [encode(r, renderer, SYSTEM) for r in useful]
    val_set = [encode(r, renderer, SYSTEM) for r in tune]
    rng = Random(145372)
    with tinker.ServiceClient() as service:
        client = service.create_training_client_from_state((BASE/"training-checkpoint.txt").read_text().strip()).result()
        prior = batch_lp(client,train_set)
        training = [tinker.Datum(model_input=d.model_input, loss_fn_inputs=dict(d.loss_fn_inputs,
                        reference=torch.log_softmax(scores/TEMPERATURE, dim=-1)))
                    for d,scores in zip(train_set,prior,strict=True)]
        def evaluate():
            return summarize(tune,[int(v.argmax()) for v in batch_lp(client,val_set)])
        initial = evaluate()
        report = dict(train=len(rows), informative=len(useful), tune=len(tune), initial=initial, epochs=[],selected_epoch=0)
        best = quality(initial)
        selected = (BASE/"sampler-checkpoint.txt").read_text().strip()
        for epoch in (1,2):
            rng.shuffle(training)
            for i in range(0,len(training),16):
                backward = client.forward_backward_custom(training[i:i+16],loss)
                step = client.optim_step(tinker.AdamParams(learning_rate=.00008))
                backward.result()
                step.result()
            metrics = evaluate()
            report["epochs"].append(metrics)
            if quality(metrics)>best:
                selected = client.save_weights_for_sampler(f"forward-pass-returns-e{epoch}",ttl_seconds=7*86400).result().path
                best = quality(metrics)
                report["selected_epoch"] = epoch
            print("Tuning epoch",epoch, metrics,flush=True)
        save(OUT/"learning.json",report)
        (OUT/"sampler-checkpoint.txt").write_text(selected+"\n")


def served(rows,checkpoint):
    session = DecisionCache(CACHE,"",checkpoint)
    try:
        with ThreadPoolExecutor(5) as pool:
            return list(pool.map(lambda r: KEYS.index(session.choose(r["text"],SYSTEM)),rows))
    finally:
        session.db.close()


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=SYSTEM, train="reference-screen",tune="reference-first",held="student-second",
        reward="30 s goals for minus 1.5 per goal against, minus 0.20 per own-half loss and plus 0.15 for controlled eight-metre progress in the first five seconds.",
        method="Optimize the binary expected simulator return of the two native buttons, KL 0.035, temperature 1.7. Two epochs, batch 16, learning rate 0.00008. Select among initial and both trained epochs on tune goal difference, then estimated concessions and reward. Held must mix buttons, choose at least five lofts, improve goal difference versus routine carrying without increasing concessions or own-half losses, to proceed to independent reactive tests."))
    load_dotenv(ROOT/".env")
    if not (OUT/"sampler-checkpoint.txt").is_file():
        train(dataset("screen","reference"),dataset("first","reference"))
    rows = dataset("second","student")
    untreated = served(rows,(BASE/"sampler-checkpoint.txt").read_text().strip())
    selected = served(rows,(OUT/"sampler-checkpoint.txt").read_text().strip())
    carry = summarize(rows,[0]*len(rows))
    chosen = summarize(rows,selected)
    good = (chosen["loft"]>=5 and chosen["carry"]>0 and quality(chosen)[0]>quality(carry)[0]
            and chosen["ga"]<=carry["ga"] and chosen["own_half_loss"]<=carry["own_half_loss"])
    report = dict(ordinary_carry=carry,neutral_prompt=summarize(rows,untreated),selected=chosen,changed_from_neutral=sum(
        a!=b for a,b in zip(selected,untreated,strict=True)),passed=good,decisions=[
        dict(seed=r["seed"],tick=r["tick"],neutral=KEYS[a],selected=KEYS[b]) for r,a,b in zip(rows,untreated,selected,strict=True)])
    save(OUT/"held-served.json",report)
    print({k:v for k,v in report.items() if k!="decisions"},flush=True)


if __name__=="__main__":
    main()
