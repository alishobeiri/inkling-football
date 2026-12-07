"""Verify what the outfielder's queued kick actually did in both branches of the goal replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import json
import sys
from attribute_native_offside_touches import FUNCTION,TOUCH
from build_referee_touch_observer import OUT as TOUCH_LIB
from match_store import load_match,save
from phase_controls import native_controls,options
from test_interrupted_pass_aim import OUT
from trace_native_concessions import OFFICIAL


def main():
    lib=TOUCH_LIB.with_name("referee-pass-observer");sys.path.insert(0,str(lib))
    import _gameplayfootball
    assert Path(_gameplayfootball.__file__).resolve()==lib/"_gameplayfootball.so"
    from football_loop import football,state
    from evaluate_inkling import simulator_slot
    api=ctypes.CDLL(_gameplayfootball.__file__);api.football_audit_open.argtypes=[ctypes.c_char_p];api.football_audit_step.argtypes=[ctypes.c_int]
    seed=1291233906;t=json.loads((OUT/"focal-video-trace.json").read_text());g=load_match(OFFICIAL/f"match-{seed}.json")
    fs=g["features"];setname,ids,_=native_controls(*options(fs));start=t["start"];request=1157
    scenario=json.loads((OFFICIAL/"settings.json").read_text())["scenario"]
    results={}
    with TemporaryDirectory() as d,simulator_slot():
        core=football.create_environment(env_name=scenario,representation="raw",other_config_options=dict(
            action_set=setname,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=core.reset()[0]
            for r in g["decisions"][:request]:raw=core.step(ids[r["action"]])[0][0]
            before=core.get_state()
            for mode in ("usual","wide"):
                core.set_state(before);s=g["decisions"][request]["state"];log=Path(d)/mode
                assert api.football_audit_open(bytes(log))==0
                rs=g["decisions"][request:start]+t["arms"][mode]
                for r in rs[:-1]:
                    assert r["state"]==s;api.football_audit_step(r["frame"])
                    raw=core.step(ids[r["action"]])[0][0];s=state(raw,12,fs)
                assert s==rs[-1]["state"]
                api.football_audit_open(None);touches=[];kicks=[]
                for line in log.read_text().splitlines():
                    a=line.split();tick=int(a[1])
                    if a[0]=="T":
                        touches.append(dict(tick=tick,side=int(a[3]),shirt=int(a[4]),action=FUNCTION[int(a[5])],type=TOUCH[int(a[6])]))
                    if a[0]=="P" and a[3]=="0" and a[4]=="7":
                        z=rs[tick+1-request]["state"]
                        kicks.append(dict(tick=tick,action=FUNCTION[int(a[5])],target=int(a[8]),
                                          subsequent_ball_velocity=z["ball_direction"]))
                results[mode]=dict(score=s["score"],touches=touches,kicks_by_7=kicks)
        finally:core.close();api.football_audit_open(None)
    assert results["usual"]["kicks_by_7"][0]["tick"]==1173
    save(OUT/"verified-focal-touches.json",results)
    for m,r in results.items():print(m,r["score"],r["kicks_by_7"],r["touches"][:7],flush=True)


if __name__=="__main__":main()
