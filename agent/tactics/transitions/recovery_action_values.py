"""Show action returns measured on paired defensive replays from earlier hard matches."""
from functools import lru_cache
import json
from math import dist

import numpy as np

from passing_targets import held_key
from recovery_examples import geometry
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT

SYSTEM=("You control @ after an own-half turnover. Judge your running lane against the other defender's "
        "example. Earlier Inkling replays compared both first buttons and then played on. Look at goals "
        "for and against as well as whether the defense recovered the ball. Choose one displayed button."+MENU_SUFFIX)


def features(s,tag):
    x,_,(carrier,me,runner,motion,_,_)=geometry(s,0)
    directions=[k if k in UNIT else held_key(s) for k in (tag["original"],tag["alternative"])]
    locations=[me+motion+2.2*np.array(UNIT.get(k,(0.,0.))) for k in directions]
    target=carrier+4*runner
    # The last dimensions describe what changes about the two directions in this position.
    return [x[0]/2,x[1]/2,x[2]/2,x[3]/2,x[4]/2,x[5]/2,x[6],x[7]/2,x[8],x[9],
            (dist(locations[0],target)-dist(locations[1],target))/1.5,
            (locations[0][0]-locations[1][0])/1.5,
            (abs(locations[0][1])-abs(locations[1][1]))/1.5]


@lru_cache(maxsize=3)
def decode(serialized):
    rows=json.loads(serialized)
    return rows,np.array([r["x"] for r in rows])


def context(state,tag,text,cfg,exclude_seed=None):
    rows,matrix=decode(cfg["library"])
    x=features(state,tag)
    picked=[]
    seen=set()
    for j in np.argsort(np.square(matrix-x).sum(axis=1)):
        z=rows[j]
        if z["seed"] in seen or z["seed"]==exclude_seed:continue
        picked.append(z);seen.add(z["seed"])
        if len(picked)==16:break
    assert len(picked)==16
    summary=[np.asarray([z["returns"][a] for z in picked]).sum(axis=0).tolist() for a in ("current","alternative")]
    def describe(k,totals):
        gf,ga,regain,penetrations=totals
        return f"{k} scored {gf}, conceded {ga}, recovered within 3 s in {regain}, allowed central box access in {penetrations}"
    info="Our own 16 comparable hard turnovers, each replayed both ways for 20 s. "
    return text+" "+info+" | ".join(describe(k,v) for k,v in zip(tag["options"],summary)),summary
