"""Run paired hard fixtures with the incumbent, the outlet context, and a learned opportunity filter."""
import json
import shutil
import subprocess
import sys

from audit_first_hard_concessions import OUT as PARENT
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from test_hard_comeback_rl import STUDY as PREVIOUS
from receipt_outlet import SYSTEM
from sampling_protocol import MENU_SUFFIX

STUDY=PARENT/"reactive-outlet"
GROUPS={"development":list(range(18845,18865)),"confirmation":list(range(18865,18885))}


def player(mode):
    base=PREVIOUS/"player"
    if mode=="usual":return base
    cfg=json.loads((base/"features.json").read_text())
    settings={"variant":"geometry"}
    system=SYSTEM
    if mode=="learned":
        settings=json.loads((STUDY/"estimator.json").read_text())
    elif mode=="rl":
        adapter=STUDY/"adapter"
        if not json.loads((adapter/"held-served.json").read_text())["passed"]:
            raise ValueError("The trained receipt policy failed its held-out screen")
        settings["sampler"]=(adapter/"sampler-checkpoint.txt").read_text().strip()
    elif mode in ("coached","calibrated","destinations"):
        paragraphs=(STUDY/"coaching/fable.txt").read_text().strip().split("\n\n")
        advice=next(p for p in paragraphs if p.startswith("Contested first touch in our half"))
        system="You control @. Our goal is left. "+advice+" Choose one displayed button."+MENU_SUFFIX
        if mode=="calibrated":
            heads=json.loads((STUDY/"likelihoods/heads.json").read_text())
            if not heads:raise RuntimeError("No validated probability estimates")
            cfg["passing_target_comparison"]["receipt_outlet_odds"]=heads
        elif mode=="destinations":
            cfg["passing_target_comparison"]["receipt_outlet_targets"]=json.loads((STUDY/"destinations/model.json").read_text())
    elif mode!="geometry":raise ValueError(mode)
    cfg["passing_target_comparison"].update(receipt_outlet=settings,receipt_outlet_system=system)
    dest=STUDY/"players"/mode
    dest.mkdir(parents=True,exist_ok=True)
    frozen_json(dest/"features.json",cfg)
    for filename in ("tactics.txt","sampler-checkpoint.txt"):
        if not (dest/filename).exists():shutil.copyfile(base/filename,dest/filename)
        assert (dest/filename).read_bytes()==(base/filename).read_bytes()
    return dest


if __name__=="__main__":
    phase,mode=sys.argv[1:]
    STUDY.mkdir(exist_ok=True)
    frozen_json(STUDY/"design.json",dict(seeds=GROUPS,method="Compare identical hard fixtures with the retained comeback player. "
        "The two alternatives offer a short pass against the actual movement button only on the first frame of controlled own-half "
        "possession before the first concession. The geometry prompt shows projected room on the run, cover behind the ball, and "
        "the likely receiver and passing lane. The learned version selects opportunities using paired returns from earlier simulator "
        "forks. Use all forty fixtures for the geometry comparison. Freeze the learned policy before testing it on these fixtures. "
        "Report scoring, concessions, wins and clean wins on both halves separately. Promotion requires fewer concessions, "
        "more clean wins and no fewer wins pooled, at least 95 percent of control scoring, and no increase in concessions in confirmation."))
    folder=STUDY/phase/mode
    result=play(folder,"hard","usual",GROUPS[phase],"frozen",None,None,None,player(mode))
    print(phase,mode,{k:result[k] for k in ("wins","draws","losses","goals_for","goals_against","clean_wins")},flush=True)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(folder)],check=True)
