"""Measure the next directional command on verified high passes actually struck in our half."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from benchmark_reference_hard import OUT as BENCH
from compare_hard_buildup import one
from match_store import save
from play_crowded_warning import read
from player_context import ACTIONS

OUT=BENCH/"physical-loft-aim"
DIRECTIONS=set(ACTIONS[1:9])


def classify(frames,touches,buttons,controlled):
    names=[b if isinstance(b,str) else ACTIONS[b] for b in buttons]
    events=[]
    for j,(t,ms,side,shirt,act,kind) in enumerate(touches):
        if not 0<=t<len(frames) or side or not shirt or act!=6 or kind:continue
        mode,score,_,_,x=frames[t]
        if mode or x>=0:continue
        inputs=[]
        for k in range(t,max(-1,t-20),-1):
            m,sc,team,owner,_=frames[k]
            if m or sc!=score or team==1 or (team==0 and owner!=shirt):break
            if controlled[k]!=shirt:continue
            if names[k] in ("short_pass","long_pass","shot"):break
            if names[k]=="high_pass":inputs.append(k)
        # Repeated press frames form one request only if consecutive.
        requests=[k for k in reversed(inputs) if k-1 not in inputs]
        row=dict(tick=t,shirt=shirt,possible_requests=len(requests),follow=None,delay=None,teammate=None,progress=None)
        if len(requests)==1:
            k=requests[0];row["delay"]=t-k
            if k<t:row["follow"]=names[k+1]
        for k,_,team,n,_,_ in touches[j+1:]:
            if k>=len(frames) or k>t+50:break
            if not team and n==shirt:continue
            if any(z[0] or z[1]!=score for z in frames[t:k+1]):break
            row.update(teammate=team==0,progress=bool(team==0 and 54.4*(frames[k][4]-x)>=8))
            break
        events.append(row)
    return events


def summarize(rows):
    eligible=[r for r in rows if r["delay"] is not None and r["delay"]>0]
    categories={}
    for name,items in (("direction",[r for r in eligible if r["follow"] in DIRECTIONS]),
                       ("other",[r for r in eligible if r["follow"] not in DIRECTIONS])):
        categories[name]=dict(kicks=len(items),teammate_next=sum(r["teammate"] is True for r in items),
                              advanced_eight_metres=sum(r["progress"] is True for r in items),observed_next=sum(r["teammate"] is not None for r in items))
    return dict(actual_home_half_lofts=len(rows),eligible=len(eligible),request_counts=Counter(r["possible_requests"] for r in rows),
                first_follow=Counter(r["follow"] for r in eligible),categories=categories)


def main():
    seeds=read(BENCH/"design.json")["seeds"];results={}
    with ProcessPoolExecutor(3) as pool:
        for name in ("inkling","reference"):
            (OUT/name).mkdir(parents=True,exist_ok=True)
            rs=[r for game in pool.map(one,[(s,name,OUT.name) for s in seeds]) for r in game]
            results[name]=summarize(rs)
            assert results[name]["actual_home_half_lofts"]==read(BENCH/"buildup.json")[name]["loft_kicked"]
    save(OUT/"report.json",results);print(results,flush=True)


if __name__=="__main__":
    main()
