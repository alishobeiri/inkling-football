"""Show a real interception and completion with the same engine-selected target."""
from audit_pre_receipt_motion import groups
from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from play_crowded_warning import read
from render_receiver_place_decision import render_pair
from test_hard_pass_commitment import OUT


def main():
    for path in sorted(groups()["screen"]):
        choices=read(OUT/"screen"/path.name.replace("match-","seed-"))["records"]
        contacts=read(OUT/"physical/screen"/path.name)
        for r,c in zip(choices,contacts,strict=True):
            a,b=c["arms"]["current"],c["arms"]["read"];x,y=a["kick"],b["kick"]
            if (not x or not y or x["target"]!=y["target"] or not a["after_kick"] or not b["after_kick"]
                    or a["after_kick"]["side"]!=0 or b["after_kick"]["side"]!=1):continue
            game=load_match(path);t=r["tick"];n=x["target"]
            assert game["decisions"][t-1]["reply"]=="h" and r["chosen"]=="h"
            case=dict(seed=r["seed"],tick=t,arms={})
            for k,z in r["arms"].items():
                checks={str(i):state_hash(game["decisions"][t+i]["state"]) for i in range(71)} if k=="current" else {"0":state_hash(game["decisions"][t]["state"])}
                case["arms"][k]=dict(buttons=z["buttons"],checks=checks)
            render_pair(path,case,("current","read"),("One high-pass request","Repeat high pass"),
                        OUT/"same-target-replay.mp4",headline=f"Both passes targeted our #{n}. Who touched the ball next?",post_ticks=70)
            save(OUT/"video.json",dict(seed=r["seed"],tick=t,target=n,verified_physical=c,
                example="First matched case where both physical kicks targeted the same shirt, with teammate next after the ordinary follow-up and opponent next after the repeat."))
            return
    raise ValueError("No qualifying matched touches")


if __name__=="__main__":main()
