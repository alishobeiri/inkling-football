"""Measure full-time impact across 180 previous hard opponents, including all unaffected matches."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json,sqlite3,subprocess,sys
from audit_pre_receipt_motion import groups
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE,play
from lead_contact_policy import decide
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from play_early_ground_outlet import OUT as FULL
from sampling_protocol import defense_sampler,policy_id

OUT=FULL/"archived-fixtures"
class Offered(Exception):
    pass
@lru_cache(maxsize=1)
def connection():
    return sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
@lru_cache(maxsize=50000)
def cached(pol,text):
    row=connection().execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(pol,text)).fetchone()
    assert row
    return json.loads(row[0])["key"]
def examine(job):
    group,p=job;dest=OUT/"prefixes"/group/p.name
    if dest.exists():return read(dest)
    g=load_match(p);fs=read(FULL/"player/features.json")
    assert all(v==fs[k] for k,v in g["features"].items() if k!="lead_contact")
    assert g["features"]["lead_contact"]=={k:v for k,v in fs["lead_contact"].items() if k!="early_ground_outlet"}
    assert any(r["seed"]==g["seed"] and r["verified_decisions"]==3001 for r in read(p.parent/"verified-decisions.json"))
    cp=(p.parent/"sampler-checkpoint.txt").read_text().strip()
    assert cp==(FULL/"player/sampler-checkpoint.txt").read_text().strip()
    rows=[];trial=dict(g,features=fs,decisions=rows);system=fs["lead_contact"]["early_ground_outlet"]["system"]
    @lru_cache(maxsize=300)
    def identity(sysmsg):return policy_id(defense_sampler(fs,sysmsg,cp),sysmsg)
    def ask(messages):
        sysmsg=messages[0]["content"]
        if sysmsg==system:raise Offered()
        return cached(identity(sysmsg),messages[-1]["content"])
    first=None
    for i,r in enumerate(g["decisions"]):
        z=dict(frame=i,state=r["state"]);rows.append(z)
        try:reply=decide(trial,i,ask)
        except Offered:first=i;break
        assert reply==r["reply"],(g["seed"],i)
        z.update(reply=reply,action=r["action"])
    result=dict(seed=g["seed"],first_offer=first,identical_prefix=i if first is not None else i+1,score=g["score"])
    save(dest,result);return result
def run_group(group,needed):
    if not needed:return []
    dest=OUT/"matches"/group;seeds=sorted(r["seed"] for r in needed)
    summary=play(dest,"hard","usual",seeds,"frozen",None,None,None,FULL/"player")
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"--verify",str(dest)],check=True)
    return list(zip(seeds,summary["scores"],strict=True))
def main():
    gs=groups();OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in ps] for k,ps in gs.items()},method="Complement the separate prospective test. Include all 180 archived fixtures of the selected policy. On its previously native-verified trajectory, reconstruct every candidate decision with the original hosted action cache until the first genuine new passing offer. If all 3001 decisions are identical, deterministic full-time scores are proven equal. Otherwise play and independently verify the candidate from kickoff to full time. These are retrospective matches, including the positions used to develop the prompt. Do not promote from this sample."))
    for k in gs:(OUT/"prefixes"/k).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        rows={k:list(pool.map(examine,[(k,p) for p in ps])) for k,ps in gs.items()}
    needed={k:[r for r in rs if r["first_offer"] is not None] for k,rs in rows.items()}
    print("Matched archive offers", {k:len(v) for k,v in needed.items()},flush=True)
    with ThreadPoolExecutor(3) as pool:
        jobs={k:pool.submit(run_group,k,rs) for k,rs in needed.items()}
        changed={k:dict(j.result()) for k,j in jobs.items()}
    report={};pooled=[]
    for k,rs in rows.items():
        pairs=[]
        for r in rs:
            alt=changed[k].get(r["seed"],r["score"])
            if r["first_offer"] is not None:
                g=load_match(OUT/"matches"/k/f"match-{r['seed']}.json")
                assert next(z["frame"] for z in g["decisions"] if z.get("early_ground_outlet"))==r["first_offer"]
            pairs.append(dict(seed=r["seed"],baseline=r["score"],early=alt,first_offer=r["first_offer"]))
        report[k]={a:score_totals([r[a] for r in pairs]) for a in ("baseline","early")}
        report[k].update(offers=len(needed[k]));pooled.extend(pairs)
    summary={a:score_totals([r[a] for r in pooled]) for a in ("baseline","early")};summary["eligible_matches"]=sum(r["first_offer"] is not None for r in pooled)
    save(OUT/"result.json",dict(groups=report,pooled=summary,pairs=pooled));print(summary,flush=True)
if __name__=="__main__":
    if sys.argv[1:2]==["--verify"]:
        from compare_pending_pass_matches import verify_one
        p=Path(sys.argv[2]);files=sorted(p.glob("match-*.json"))
        with ProcessPoolExecutor(2) as pool:rs=list(pool.map(verify_one,files))
        assert all(r["verified_decisions"]==3001 for r in rs)
        save(p/"verified-decisions.json",rs)
    else:main()
