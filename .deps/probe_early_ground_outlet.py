"""Offer a ground outlet earlier, when native evidence favors completing and keeping the pass."""
from pathlib import Path
import sys
from check_pass_before_challenge import OUT as RELEASE
from fit_carrier_turnover_value import OUT as CARRY
from fit_clean_win_value import probability
from fit_safe_ground_outlet import OUT as RECEIPT,facts
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from probe_forward_carry_outlet import run
from probe_incoming_receiver_policy import engine
from sampling_protocol import MENU_SUFFIX

OUT=RECEIPT/"early-passing-choice"
SYSTEM=("You are @ in your own half. Compare carrying into the next second with passing while the ball is playable. "
        "Protect possession and choose a pass that helps the next attack. Choose one displayed button."+MENU_SUFFIX)
METHOD=("Offer up to three separated ground outlets before a high-risk challenge: carry-risk estimate from 12 percent up to the frozen "
        "warning threshold, current opponent gap at least 2.5 metres and retained-outlet prediction in the top training quartile. "
        "Exclude projected goalkeeper and offside options. No named recipient is promised. Both paths use live Inkling for fifteen seconds. "
        "Require five changed choices, strictly fewer own-half losses, no fewer outlets, no extra concessions and no worse goal difference in "
        "the second forty and random sixty sets independently. Only matched results count.")
def setup_offer(path,group):
    seed=int(path.stem[6:]);rs=read(CARRY/(group+"-examples.json"));ticks={r["tick"]:r for r in rs if r["seed"]==seed and r["key"]=="6"}
    carry=read(CARRY/"model.json");release=read(RELEASE/"heads.json")["chosen"];ret=read(RECEIPT/"model.json")
    def offer(rows,i,key,_):
        if key!="6" or i not in ticks:return
        r=ticks[i];risk=float(probability(r["x"],carry["chosen"]))
        if risk<.12 or risk>=carry["cut"] or r["x"][0]<2.5:return
        s=rows[i]["state"];head=held_key(s)
        if not head:return
        target=route(s,head,"p")
        if not target or target["offside"] or target["shirt"]==0:return
        x=facts(rows,i,release,target);chance=float(probability(x,ret["chosen"]))
        if chance<ret["cut"]:return
        a="6=carry forward";b="p=play a short ground pass on your current heading"
        if (s["steps_left"]+s["active"])%2:a,b=b,a
        text=(f"Our goal is left. @ #{s['active']} controls the ball, nearest opponent {r['x'][0]:.1f} m away. "
              f"Estimated risk a straight carry loses the ball in our half within 1 s: {round(risk*10)*10}%. "
              f"Estimated chance a ground pass is kicked, reaches an outfield teammate before an opponent, "
              f"and we hold possession through the next three ticks: {round(chance*10)*10}%. Direction at contact can change the target. "
              f"The current passing lane goes {target['gain']:+.0f} m upfield. {a} | {b}")
        return text,dict(original=key,options=["6","p"],receiver=target["shirt"],risk=round(risk,3),retained=round(chance,3))
    return offer
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);g=sys.argv[3];engine(p,g,OUT,SYSTEM,setup_offer(p,g),model_path=RECEIPT/"model.json",observe_possession=True)
    else:
        assert all(read(RECEIPT/"report.json")[k]["passed"] for k in ("first","second"))
        run(OUT,SYSTEM,__file__,METHOD)
