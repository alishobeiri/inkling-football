"""Try a recovery run that can also steer a delayed pass away from our goal."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import cos, dist, hypot, pi, sin
from pathlib import Path
import json
import sys

from branch_return_run import collect
from challenged_kick import challenged
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from evaluate_inkling import DecisionCache
from match_store import load_match, save
from onside_passing import POWER, margin
from passing_targets import held_key, receivers, receiver_on_heading
from player_context import KEY_TO_ACTION
from predict_challenged_kicks import OUT as FORECAST
from probe_moving_short_target import engine
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from tactical_context import KEYS
from trace_native_concessions import source

OUT = FORECAST.parent / "recover-toward-a-safe-outlet"
SYSTEM = ("You control @ and defend the left goal. After a challenge a pass you already requested may "
          "still fire. If a run also puts you on course to recover the ball, you can use that direction "
          "to aim the delayed pass upfield. Choose one displayed button." + MENU_SUFFIX)
UNIT = {k:(cos(j*pi/4),sin(j*pi/4)) for j,k in enumerate(KEYS)}


def opportunity(rows,i,key):
    if key not in KEYS+"5rRx":
        return
    q = challenged(rows,i)
    if not q:
        return
    start,_ = q
    s = rows[i]["state"]
    shirt = s["active"]
    bx,by = metres(s["ball"])
    x,y = metres(s["ours"][shirt])
    if bx > -8 or dist((x,y),(bx,by)) > 5:
        return
    power = POWER[rows[start]["reply"]]
    pitch = receivers(s,rows[i-1]["state"])
    original = key if key in KEYS else held_key(s)
    if original is None or key == "x":
        return
    recipient,ox,oy = receiver_on_heading(*pitch,original,power)
    # Protect the goal when the estimated destination is the keeper, behind the ball,
    # or brings the ball infield in our defensive third.
    if recipient and ox*54.4 >= bx-2 and (bx > -18 or abs(oy)*54.4 >= abs(by)-4):
        return
    prev_ball = metres(rows[i-1]["state"]["ball"])
    # Extrapolate two ticks from actual visible displacement and cap loose-ball travel.
    dx,dy = bx-prev_ball[0],by-prev_ball[1]
    scale = min(2,3/max(.01,hypot(dx,dy)))
    dx,dy = bx+scale*dx-x,by+scale*dy-y
    length = hypot(dx,dy)
    if length < .5:
        return
    def align(k):
        u,v = UNIT[k]
        return (dx*u+dy*v)/length
    options = []
    for heading in ("6", "3" if by >= 0 else "9"):
        candidate, tx, _ = receiver_on_heading(*pitch,heading,power)
        if not candidate or tx*54.4 < bx+2 or margin(s,candidate) > -1:
            continue
        gain = align(heading) - align(original)
        if align(heading) >= .62 and gain >= .30:
            options.append((align(heading),heading,candidate))
    if not options:
        return
    _,aim,target = max(options)
    text = (f"After the challenge, {aim} runs toward the ball's path. If your earlier pass still fires, "
            f"that heading points upfield toward #{target}. {aim}=run toward the ball and aim upfield | "
            f"{key}={KEY_TO_ACTION[key].replace('_',' ')}")
    return dict(start=start, key=key, aim=aim, target=target, text=text)


def scan(path):
    g = load_match(path)
    rows = g["decisions"]
    seen = set()
    found = []
    for i,row in enumerate(rows):
        q = opportunity(rows,i,row["reply"])
        if q and q["start"] not in seen and i+130 < len(rows):
            seen.add(q["start"])
            found.append(dict(seed=g["seed"],tick=i,**q))
    return found


def files(stage):
    if stage in ("archive_a","archive_b"):
        from probe_moving_short_target import paths
        return paths(stage)
    return sorted(source(stage).glob("match-*.json"))


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Find each challenged own-half pass where the model's proposed movement aims at our keeper, behind the ball, or infield in the defensive third. Offer an upfield turn only when it projects toward the ball after two ticks, improves alignment, and points an outstanding pass toward an onside outfielder ahead. Compare every qualifying case including false alarms. Make one decision, then resume the usual policy for 13s. Evaluate recovery within two seconds, opponent shot contacts, and both teams' goals. Advance if pooled timely regains rise with no extra goals or shots allowed and no drop in goals for, on two disjoint groups with at least ten changed decisions combined."))
    dest = OUT/(stage+"-positions.json")
    if not dest.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:
            save(dest,[e for g in pool.map(scan,files(stage)) for e in g])
    return json.loads(dest.read_text())


def opening(rows,i,key,event,ask):
    q = opportunity(rows,i,key)
    assert q and all(event[k] == v for k,v in q.items())
    return ask(SYSTEM,q["text"])


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    events = plan(stage)
    seeds = {e["seed"] for e in events}
    paths = [p for p in files(stage) if int(p.stem[6:]) in seeds]
    records = []
    if paths:
        checkpoint = (paths[0].parent/"sampler-checkpoint.txt").read_text().strip()
        db = DecisionCache(CACHE,"",checkpoint)
        try:
            records = collect(paths,stage,db,OUT,__file__)
        finally:
            db.db.close()
    assert len(records) == len(events)
    counts = {}
    for arm in ("usual","run"):
        c = Counter()
        for record in records:
            a = record["outcomes"][arm]
            c.update(changed=a["buttons"][0]!=record["event"]["key"], goals_for=a["gf"],
                     goals_against=a["ga"], shots_against=len(a["shots"]),
                     recovered_2s=a["regained"] is not None and a["regained"] <= 20)
        counts[arm] = c
    save(OUT/(stage+".json"),dict(positions=len(records),counts=counts,records=records))
    print(stage,len(records),counts,flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--engine":
        engine(Path(sys.argv[2]),sys.argv[3],opening=opening,output=OUT,variant="run",measure_defense=True)
    elif sys.argv[1] == "scan":
        for stage in sys.argv[2:]:
            print(stage,len(plan(stage)),flush=True)
    else:
        for stage in sys.argv[1:]:
            run(stage)
