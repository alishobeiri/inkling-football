"""Play a full 11v11 keyboard match against the football-trained Inkling 2 Mini."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic


ROOT = Path(__file__).resolve().parent
SCENARIO = "11_vs_11_hard_stochastic"
DEFAULT_PROFILE = ROOT / "runs/showcase/players/established"
if not (DEFAULT_PROFILE/"features.json").is_file():
    DEFAULT_PROFILE = ROOT/"runs/keyboard/profile"


def sampler(args):
    from dotenv import load_dotenv
    from evaluate_inkling import DecisionCache
    from first_defender_at_loss import reconsider as respond_to_loss
    from lead_contact_policy import decide
    from phase_controls import keys_for, options
    from player_context import system_prompt
    from wide_delivery import reconsider as defend_cross

    load_dotenv(ROOT / ".env")
    profile = args.profile
    features = json.loads((profile/"features.json").read_text())
    cfg = features["passing_target_comparison"]["hard_defense_rl"]
    cfg["sampler"] = os.getenv("INKLING_DEFENSE_CHECKPOINT") or cfg.get("sampler")
    if not cfg["sampler"]:
        raise ValueError("Set INKLING_DEFENSE_CHECKPOINT to the defensive specialist's Tinker sampler URI.")
    main_path = profile/"sampler-checkpoint.txt"
    checkpoint = os.getenv("INKLING_CHECKPOINT") or (main_path.read_text().strip() if main_path.exists() else None)
    if not checkpoint:
        raise ValueError("Set INKLING_CHECKPOINT to the main football adapter's Tinker sampler URI.")
    main_text = system_prompt(12, SCENARIO, 1, (profile/"tactics.txt").read_text().strip())
    data = dict(view=12,features=features,system_prompt=main_text,decisions=[],seed=args.seed)
    shared = ROOT/"runs/reliability/v03/hosted-actions.sqlite"
    cache_path = shared if shared.exists() else ROOT/"runs/keyboard/hosted-actions.sqlite"
    cache_path.parent.mkdir(parents=True,exist_ok=True)
    cache = DecisionCache(cache_path, main_text, checkpoint)
    cache.register_specialists(features)
    actions = keys_for(*options(features))
    def choose(messages):
        return cache.choose(messages[1]["content"],messages[0]["content"])
    try:
        print(json.dumps({"ready":True}),flush=True)
        for line in sys.stdin:
            s = json.loads(line)
            i = len(data["decisions"])
            row = dict(frame=i,state=s)
            data["decisions"].append(row)
            key = decide(data,i,choose)
            key = respond_to_loss(data,i,defend_cross(data,i,key,choose),choose)
            row.update(reply=key,action=actions[key])
            print(json.dumps(key),flush=True)
    finally:
        cache.db.close()
        for client in cache.specialists.values():
            client.db.close()


class Keyboard:
    """Queue taps while inference is pending. Each simulation tick takes one native action."""
    def __init__(self, pg):
        self.pg = pg
        self.taps = deque()
        self.held = set()
        self.moves = {(0,-1):"top",(1,-1):"top_right",(1,0):"right",(1,1):"bottom_right",
                      (0,1):"bottom",(-1,1):"bottom_left",(-1,0):"left",(-1,-1):"top_left"}
        self.toggles = (({pg.K_LSHIFT,pg.K_RSHIFT},"sprint","release_sprint"),
                        ({pg.K_SPACE},"pressure","release_pressure"))
        self.buttons = {pg.K_s:"short_pass",pg.K_d:"shot",pg.K_a:"high_pass",pg.K_w:"long_pass",
                        pg.K_q:"switch",pg.K_f:"sliding"}

    def event(self, event):
        if event.type == self.pg.KEYDOWN:
            if event.key in self.buttons and event.key not in self.held:
                self.taps.append(self.buttons[event.key])
            self.held.add(event.key)
        elif event.type == self.pg.KEYUP:
            self.held.discard(event.key)

    def reset(self):
        self.held.clear()
        self.taps.clear()

    def action(self, sticky):
        pg = self.pg
        vec = (int(pg.K_RIGHT in self.held)-int(pg.K_LEFT in self.held),
               int(pg.K_DOWN in self.held)-int(pg.K_UP in self.held))
        direction = self.moves.get(vec)
        if direction and direction not in sticky:
            return direction
        if self.taps:
            return self.taps.popleft()
        for keys, on, off in self.toggles:
            if bool(keys & self.held) != (on in sticky):
                return off if on in sticky else on
        if not direction and any(k in sticky for k in self.moves.values()):
            return "release_direction"
        return "idle"


def play(args):
    import numpy as np
    import pygame as pg
    from football_loop import football, state
    from phase_controls import keys_for, native_controls, options

    features = json.loads((args.profile/"features.json").read_text())
    controls = options(features)
    opponent = keys_for(*controls)
    model_sticky = native_controls(*controls)[2]
    native,ids,sticky = native_controls(True,True,True)
    positions = [sticky.index(name) for name in model_sticky]
    client = subprocess.Popen([str(args.inference_python), "-u", __file__, "--sampler", "--profile",
        str(args.profile), "--seed", str(args.seed)], stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    env = None
    worker = ThreadPoolExecutor(1)
    def receive():
        line = client.stdout.readline()
        if not line:
            raise RuntimeError("Inkling inference stopped. See the terminal for the checkpoint or connection error.")
        return json.loads(line)
    def ask(s):
        client.stdin.write(json.dumps(s)+"\n")
        client.stdin.flush()
        key = receive()
        if key not in opponent:
            raise ValueError(f"Unknown opponent action {key!r}")
        return key
    try:
        if receive() != {"ready":True}:
            raise RuntimeError("Could not initialize the opponent")
        env = football.create_environment(env_name=SCENARIO,representation="raw",render=True,
            number_of_left_players_agent_controls=1,number_of_right_players_agent_controls=1,
            other_config_options=dict(action_set=native,game_engine_random_seed=args.seed,episode_number=args.seed%2,
                                      render_resolution_x=960,render_resolution_y=540))
        obs = env.reset()
        pg.display.init()
        pg.font.init()
        screen = pg.display.set_mode((960,620))
        pg.display.set_caption("Inkling Football | You vs Inkling 2 Mini")
        clock = pg.time.Clock()
        font = pg.font.Font(None,25)
        hint_font = pg.font.Font(None,19)
        keys = Keyboard(pg)
        running,done,quit_game = False,False,False
        pending,frame,last_step = None,0,0.
        picture = None
        def view():
            nonlocal picture
            left,right = obs
            if list(left["score"]) != list(right["score"])[::-1]:
                raise RuntimeError("Team scores disagree")
            picture = pg.surfarray.make_surface(np.ascontiguousarray(left["frame"].transpose(1,0,2)))
        view()
        if args.smoke_test:
            running=True
            pg.event.post(pg.event.Event(pg.KEYDOWN,key=pg.K_RIGHT))
        while not quit_game:
            for e in pg.event.get():
                if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                    quit_game=True
                elif e.type==pg.KEYDOWN and e.key in (pg.K_RETURN,pg.K_p) and not done:
                    running=not running
                    keys.reset()
                elif e.type==pg.WINDOWFOCUSLOST and not args.smoke_test:
                    running=False
                    keys.reset()
                elif running:
                    keys.event(e)
            if running and not quit_game and not done:
                if pending is None:
                    rival=dict(obs[1],sticky_actions=np.asarray(obs[1]["sticky_actions"])[positions])
                    pending=worker.submit(ask,state(rival,12,features))
                if pending.done() and monotonic()-last_step>=.1:
                    action=keys.action({s for s,on in zip(sticky,obs[0]["sticky_actions"],strict=True) if on})
                    reply=pending.result()
                    obs,_,done,_=env.step([ids[action],ids[opponent[reply]]])
                    pending=None
                    frame+=1
                    last_step=monotonic()
                    view()
                    if args.smoke_test and frame==1:
                        if action!="right" or not np.allclose(obs[0]["right_team"],-obs[1]["left_team"]):
                            raise RuntimeError("Keyboard or mirrored opponent failed")
                    if args.smoke_test and frame==8:
                        print("Verified eight 3D match ticks with keyboard input and hosted opponent actions.",flush=True)
                        quit_game=True
            screen.fill((20,28,25))
            screen.blit(picture,(0,0))
            a,b=map(int,obs[0]["score"])
            status=("Full time" if done else "Playing" if running else "Press Enter to play")
            screen.blit(font.render(f"You  {a} - {b}  Inkling     |     {status}",True,(248,247,235)),(16,548))
            help_line="Arrows move   S pass   W long pass   A lob   D shoot   Shift sprint   Q switch   Space press   F slide   P pause   Esc quit"
            screen.blit(hint_font.render(help_line,True,(211,226,216)),(16,587))
            pg.display.flip()
            clock.tick(40)
    finally:
        client.terminate()
        client.wait()
        worker.shutdown(wait=True,cancel_futures=True)
        if env is not None:
            env.close()
        pg.quit()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",type=Path,default=DEFAULT_PROFILE,help="Football policy profile directory")
    parser.add_argument("--seed",type=int,default=41207,help="Kickoff seed")
    sdk=ROOT/".training/bin/python"
    parser.add_argument("--inference-python",type=Path,default=sdk if sdk.exists() else sys.executable,
                        help="Python environment containing the Tinker SDK and tml-renderers")
    parser.add_argument("--smoke-test",action="store_true",help="Check keyboard input, mirrored play and hosted actions for eight ticks")
    parser.add_argument("--sampler",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not 0<=args.seed<2**31:
        parser.error("Seed must be between 0 and 2147483647")
    if args.sampler:
        sampler(args)
    else:
        play(args)


if __name__=="__main__":
    main()
