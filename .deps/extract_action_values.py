"""Extract distinct observed decision windows from the archive for spatial action-value estimation."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import blake2b
from pathlib import Path
import sys

import numpy as np
import orjson

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save
from phase_controls import keys_for

OUT=ROOT/"runs/action-goal-values"
TMP=Path("/private/tmp/inkling-action-value-obs-v1")
DIFFICULTY={"11_vs_11_stochastic":"medium","11_vs_11_easy_stochastic":"easy","11_vs_11_hard_stochastic":"hard"}
ACTIONS=list(keys_for(True,True,True).values())
NUM={a:i for i,a in enumerate(ACTIONS)}
DIRECTIONS=("right","bottom_right","bottom","bottom_left","left","top_left","top","top_right")
DIR={k:i for i,k in enumerate(DIRECTIONS)}
MODES=("normal","kickoff","goal_kick","free_kick","corner","throw_in","penalty")
HORIZON=100
DTYPE=np.dtype([("t","<u2"),("ax","<i2"),("ay","<i2"),("bx","<i2"),("by","<i2"),("a","u1"),
                ("phase","u1"),("mode","u1"),("direction","u1"),("run","u1"),("was_running","u1"),
                ("gf","u1"),("ga","u1"),("pos_goal","u1"),("opp_goal","u1"),("motion_dir","u1")])


@lru_cache(maxsize=2048)
def scenario(folder):
    for p in (folder/"settings.json",folder.parent/"config.json"):
        if p.exists():
            return orjson.loads(p.read_bytes()).get("scenario","unknown")
    return "unknown"


def extract(g):
    rows=g["decisions"]
    end=g.get("final_state") or rows[-1]["after"]
    n=len(rows)
    assert n and rows[0]["frame"]==0 and g["frames"]>rows[-1]["frame"]
    result=np.zeros(n,DTYPE)
    coords=[]; scores=[]; motion=[]
    for r in rows:
        s=r["state"];f=r["frame"];a=r["action"];j=s["active"];p=s["ours"][j];b=s["ball"]
        side,carrier=s["possession"]
        phase=(0 if j==carrier else 1) if side==0 else 2 if side==1 else 3
        sticky=s["sticky"]
        held=DIR.get(a)
        if held is None:
            held=8 if a=="release_direction" else next((DIR[k] for k in sticky if k in DIR),8)
        was="sprint" in sticky
        coords.append((f,round(p[0]*1000),round(p[1]*1000),round(b[0]*1000),round(b[1]*1000),
                       NUM[a],phase,MODES.index(s["mode"]),held,a=="sprint" or was and a!="release_sprint",was,0,0,0,0,8))
        scores.append(s["score"])
        v=s.get("ours_direction"); motion.append(v[j] if v is not None else (0,0))
    result[:]=coords
    v=np.asarray(motion)
    vx,vy=v[:,0]*54.4,v[:,1]*83.6
    moving=(vx*vx+vy*vy)>.05**2
    result["motion_dir"][moving]=np.floor(np.arctan2(vy[moving],vx[moving])/(np.pi/4)+.5).astype(int)%8
    t=np.r_[result["t"].astype(int),g["frames"]]
    score=np.array(scores+[end["score"]],dtype=np.int16)
    assert np.all(np.diff(t)>0) and np.all(np.diff(score,axis=0)>=0) and list(score[-1])==g["score"]
    stop=np.searchsorted(t,t[:-1]+HORIZON,side="right")-1
    y=score[stop]-score[:-1]
    result["gf"]=y[:,0]>0;result["ga"]=y[:,1]>0
    # Also track scoring within continuous team possession, capped by the same horizon.
    # A momentarily loose ball remains in the spell until possession changes or play stops.
    own=opp=n
    sides=result["phase"];modes=result["mode"]
    for i in range(n-1,-1,-1):
        if modes[i]!=0 or i<n-1 and (score[i]!=score[i+1]).any():
            own=opp=i+1
        elif i<n-1:
            if modes[i+1]!=0:own=opp=i+1
            if sides[i+1]==2:own=i+1
            if sides[i+1]<=1:opp=i+1
        if modes[i]==0 and sides[i]<=1 and result["gf"][i]:
            result["pos_goal"][i]=score[min(own,stop[i]),0]>score[i,0]
        if modes[i]==0 and sides[i]==2 and result["ga"][i]:
            result["opp_goal"][i]=score[min(opp,stop[i]),1]>score[i,1]
    return result,t,score,stop


def mixer(v):
    v=v.copy()
    v^=v>>np.uint64(30);v*=np.uint64(0xbf58476d1ce4e5b9)
    v^=v>>np.uint64(27);v*=np.uint64(0x94d049bb133111eb)
    return v^(v>>np.uint64(31))


def windows(r,t,score,stop,finished):
    # Prefix fingerprint uses only observed state and executed buttons through the outcome horizon.
    # Stopping before the endpoint's button preserves identical windows that diverge on that next button.
    a=np.asarray(r["t"],dtype="u8")*1009+r["a"]
    for name in ("ax","ay","bx","by","phase","mode","run","direction"):
        a=mixer(a)^np.asarray(r[name],dtype="i8").astype("u8")
    a=mixer(a)^np.asarray(score[:-1,0]*256+score[:-1,1],dtype="u8")
    prefix=np.r_[np.uint64(0),np.bitwise_xor.accumulate(mixer(a))]
    key=np.zeros(len(r),dtype=[("frame","<u2"),("end","<u2"),("prefix","<u8"),("labels","<u2")])
    key["frame"]=r["t"];key["end"]=t[stop]
    key["prefix"]=prefix[stop]
    key["labels"]=score[stop,0]*256+score[stop,1]
    valid=np.ones(len(r),dtype=bool) if finished else t[:-1]+HORIZON<=t[-1]
    return key[valid],r[valid]


def process(job):
    scenario_name,seed,files=job
    digest=blake2b(digest_size=12)
    for f in files:
        st=f.stat();digest.update(f"{f}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    path=TMP/(digest.hexdigest()+".npz")
    if path.exists():
        with np.load(path,allow_pickle=False) as z:return orjson.loads(z["meta"].tobytes())
    counter=Counter();signatures=set();records=[];keys=[]
    for f in files:
        g=orjson.loads(f.read_bytes())
        if not isinstance(g,dict) or not g.get("decisions"):
            counter["without_decision_trace"]+=1;continue
        assert g["seed"]==seed
        r,t,s,stop=extract(g)
        counter.update(trace_files=1,source_decisions=len(r))
        signature=blake2b(r.tobytes()+s.tobytes()+t.tobytes()+bytes([g["finished"]]),digest_size=20).digest()
        if signature in signatures:
            counter["duplicate_trajectories"]+=1;continue
        signatures.add(signature)
        k,unique=windows(r,t,s,stop,g["finished"])
        keys.append(k);records.append(unique)
        counter.update(unique_trajectories=1,unique_trace_decisions=len(r),censored=len(r)-len(k),
                       partial_trajectories=int(not g["finished"]))
    if records:
        k=np.concatenate(keys);data=np.concatenate(records)
        _,index=np.unique(k,return_index=True)
        data=data[index];counter.update(distinct_windows=len(data),duplicate_windows=len(k)-len(data))
    else:
        data=np.empty(0,dtype=DTYPE)
    meta=dict(scenario=scenario_name,seed=seed,path=str(path),counts=counter)
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,meta=np.frombuffer(orjson.dumps(meta),dtype="u1"),rows=data)
    tmp.replace(path)
    return meta


def main():
    OUT.mkdir(exist_ok=True);TMP.mkdir(exist_ok=True)
    jobs=defaultdict(list);skipped=Counter()
    configs={}
    for f in sorted((ROOT/"runs").rglob("match-*.json")):
        flavor=scenario(f.parent)
        if flavor not in DIFFICULTY:
            skipped[flavor]+=1;continue
        try:seed=int(f.stem.split("-")[1])
        except ValueError:
            skipped["non-match summary filename"]+=1;continue
        if not (f.parent/"settings.json").exists():
            g=orjson.loads(f.read_bytes())
            if "decisions" not in g:skipped["metadata only"]+=1;continue
            seed=g["seed"]
        jobs[flavor,seed].append(f)
    args=[(k[0],k[1],v) for k,v in jobs.items()]
    args.sort(key=lambda j:-len(j[2]))
    print("snapshot",len(jobs),sum(map(len,jobs.values())),skipped,flush=True)
    from concurrent.futures import as_completed
    meta=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures=[pool.submit(process,job) for job in args]
        for i,f in enumerate(as_completed(futures),1):
            meta.append(f.result())
            if i%300==0:print("seed groups",i,len(args),flush=True)
    stats=Counter();by=defaultdict(Counter)
    for m in meta:stats.update(m["counts"]);by[DIFFICULTY[m["scenario"]]].update(m["counts"])
    save(OUT/"coverage.json",dict(total=stats,by_difficulty=by,excluded_files=skipped,groups=len(meta),actions=ACTIONS,horizon_ticks=HORIZON))
    save(TMP/"index.json",sorted(meta,key=lambda m:(m["scenario"],m["seed"])))
    print(stats,flush=True)


if __name__=="__main__":
    main()
