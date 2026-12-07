"""Compare directional short passes using only positions, movement and held controls."""
from math import dist, exp, hypot

from moving_offside import projection
from onside_passing import margin
from passing_targets import held_key
from offside_attempt import initial_request
from outlet_windup import windup
from phase_controls import keys_for
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected, ranked_receivers
from shot_preparation import metres
from tactical_context import lane_gap,xy


def targets(s):
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:return []
    origin=metres(s["ours"][n]);velocity=metres(s["ours_direction"][n])
    opponents=[j for j,on in enumerate(s["theirs_active"]) if on]
    if len(opponents)<2:return []
    head=held_key(s)
    def gap(point,ticks):
        return min(dist(point,projected(s,"theirs",j,ticks)) for j in opponents)
    pressure=gap(origin,0)
    different={}
    for aim,(u,v) in UNIT.items():
        ranks=[ranked_receivers(s,aim,t,power) for t,power in ((0,7),(4,7),(8,10))]
        shirt=ranks[1][0][1]
        if max(margin(s,shirt),projection(s,shirt,5))>-.4:continue
        player=metres(s["ours"][shirt]);dx,dy=player[0]-origin[0],player[1]-origin[1]
        length=hypot(dx,dy)
        if not 4<=length<=35:continue
        alignment=(dx*u+dy*v)/length
        if alignment<.71:continue
        stable=sum(r[0][1]==shirt for r in ranks)
        confidence=ranks[1][1][0]-ranks[1][0][0]
        # Moving opponents can close both the passing lane and the receiving space.
        dest=projected(s,"ours",shirt,6)
        now=gap(player,0);arrival=gap(dest,6)
        lane=min(gap((origin[0]+f*(dest[0]-origin[0]),origin[1]+f*(dest[1]-origin[1])),6*f)
                 for f in (.2,.4,.6,.8))
        speed=hypot(*velocity)
        body=(dx*velocity[0]+dy*velocity[1])/max(.03,speed*length)
        goal_side=min((m for m in opponents),key=lambda m:dist(player,metres(s["theirs"][m])))
        marker=metres(s["theirs"][goal_side])
        held_dot=sum(a*b for a,b in zip(UNIT.get(head,(0.,0.)),(u,v)))
        sign_y=1 if origin[1]>=0 else -1
        vector=[length,dx/length,dy*sign_y/length,abs(origin[1]),origin[0],pressure,now,arrival,
                arrival-now,lane,stable,confidence,alignment,held_dot,body,speed,
                abs(player[1]),float(shirt==0),dest[0]-origin[0],margin(s,shirt),
                (marker[0]-player[0])/max(.1,now),float(aim==head),u*velocity[0]+v*velocity[1],
                float("sprint" in s["sticky"]),dist(origin,metres(s["ball"]))]
        f=dict(shirt=shirt,aim=aim,length=round(length,1),progress=round(dx,1),marker=goal_side,
               gap=round(now,1),projected_gap=round(arrival,1),lane=round(lane,1),turn=round(body,2),
               agrees=stable,margin=round(confidence,3),held=(aim==head),vector=vector)
        preference=(stable,alignment+.22*confidence+.04*(aim==head))
        if shirt not in different or preference>different[shirt][0]:different[shirt]=preference,f
    return [x[1] for x in different.values()]


def probability(option,model):
    if "release" in model:
        return probability(option,model["release"])*probability(option,model["retained_after_kick"])
    if "paired" in model:
        return probability(dict(vector=[linear_score(option,model["paired"])]),model["calibration"])
    return 1/(1+exp(-max(-30,min(30,linear_score(option,model)))))


def linear_score(option,model):
    w=model["weights"]
    return w[0]+sum(b*max(-6,min(6,(x-m)/s)) for x,m,s,b in zip(option["vector"],model["mean"],model["scale"],w[1:]))


SYSTEM=("You control @, attacking right. Compare ground passing options before choosing a button. "
        "Room is the distance to the closest opponent. A runner can receive and still lose the next touch. "
        "A direction sets up a ground pass, which takes another button. Consider progress, the risk near our goal, "
        "and the score. Choose one shown button."+MENU_SUFFIX)


def shortlist(options,cfg):
    if len(options)<2:return []
    scored=sorted(((probability(o,cfg["models"]["named_kept"]),o) for o in options),
                  key=lambda x:x[0],reverse=True)
    # Give Inkling a more progressive alternative when it has a reasonable chance of keeping the ball.
    first=scored[0]
    second=max(scored[1:],key=lambda item:item[0]+.005*min(25,max(-20,item[1]["progress"])))
    return [first,second]


def describe(scored,choice_label,model):
    p,o=scored;dx=o["progress"]
    move=f"{abs(dx):.0f} m "+("forward" if dx>0 else "back") if abs(dx)>3 else "square"
    likely=probability(o,model)>=.75
    who=("keeper #0" if o["shirt"]==0 else f"#{o['shirt']}")
    shirt=("toward " if likely else "roughly toward ")+who
    lane="Tight passing lane" if o["lane"]<2.5 else "Clearer passing lane"
    return (f"{o['aim']}=aim {shirt} for a short pass, {o['length']:.0f} m, {move}. "
            f"{lane}. Marker {o['gap']:.0f} m away now, projected {o['projected_gap']:.0f} m in 0.6 s. "
            +choice_label).strip()


def next_play(s,shirt):
    x,y=metres(s["ours"][shirt]);bx,by=metres(s["ball"])
    depth=x+54.4
    if x<bx-.5 and 0<=depth<=7 and abs(y)<=9:
        goal_y=y-depth*(y-by)/(x-bx)
        if abs(goal_y)<=3.66:
            return (f"The receiver is {depth:.0f} m off our goal line. Extending this passing line goes "
                    "between our posts. A heavy touch risks an own goal.")
    # This is a description of currently visible support, before anyone has received the ball.
    support=[]
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    for j,on in enumerate(s["ours_active"]):
        if not on or j in (shirt,s["active"]) or max(margin(s,j),projection(s,j,4))>-.5:continue
        p=metres(s["ours"][j]);length=dist(p,(x,y))
        if not 4<=length<=20 or p[0]<x+2:continue
        pos=xy(s["ours"][j]);room=min(dist(pos,v)*54.4 for v in rivals)
        lane=lane_gap(xy(s["ours"][shirt]),pos,rivals)*54.4
        if room>=4 and lane>=2.5:support.append((length,j))
    if support:
        length,j=min(support)
        return f"#{j} offers forward support {length:.0f} m away now."
    return "No clear forward support within 20 m now."


def opening(rows,i,key,cfg):
    s=rows[i]["state"]
    if key not in ("p","h","l") or s["ball"][0]>=0 or not initial_request(rows,i):return
    available=targets(s)
    two=shortlist(available,cfg)
    if not two:return
    (p,a),(q,b)=two
    if p-q<cfg["margin"] or p<.45:return
    us,them=s["score"]
    label={"h":"lob now","p":"short ground pass now","l":"long ground pass now"}[key]
    prefix=f"@ #{s['active']} in our half, score {us}-{them}. "
    labels=("Better chance to receive and keep it for a second.","Lower chance to receive and keep it for a second.") if cfg.get("show_rank") else ("","")
    opts=[describe(pair,label_,cfg["models"]["selected"]) for pair,label_ in zip(two,labels)]
    if cfg.get("show_places"):
        from player_pass_value import place
        roles = cfg["show_places"]=="roles"
        prefix += f"Passer ({place(s,s['active'],include_role=roles)}). "
        opts = [line + f" Receiver in 0.6 s ({place(s,o['shirt'],True,roles)})."
                for line,(_,o) in zip(opts,two)]
    if cfg.get("pass_value"):
        from player_pass_value import adjustment, features
        model = cfg["pass_value"]
        nearest = min(available,key=lambda o:o["length"])
        ref = features(s,dict(nearest,kick="p"),nearest["aim"],model["mode"])
        prefix += "Values compare 30-second goal difference per 100 attempts with the nearest short pass. "
        for j,(_,o) in enumerate(two):
            vector = features(s,dict(o,kick="p"),nearest["aim"],model["mode"])
            opts[j] += f" Estimated value {100*adjustment(vector,ref,model):+.0f}."
    if cfg.get("next_play"):
        opts=[line+" "+next_play(s,o["shirt"]) for line,(_,o) in zip(opts,two)]
    if (s["steps_left"]+s["active"])%2:opts.reverse()
    opts.append(f"{key}={label}")
    return prefix+" | ".join(opts),dict(original=key,options={v["aim"]:v["shirt"] for _,v in two})


def existing_choice(rows,i,key,cfg):
    if cfg.get("box_handoff"):
        from box_receiver_handoff import choice
        offer=choice(rows,i,key,cfg["box_handoff"],cfg.get("box_switch_model"))
        if offer:
            return offer
    if cfg.get("arrival_heading"):
        if cfg.get("arrival_race"):
            from first_touch_race import offer as arrival
        else:
            from regain_first_heading import cue as arrival
        offer = arrival(rows, i, key, cfg["arrival_heading"])
        if offer:
            return offer
    if cfg.get("release_direction"):
        if cfg["release_direction"] == "routes":
            from pass_release_routes import choice
            cue = choice(rows, i, key)
        else:
            from pass_release_direction import direction_choice
            cue = direction_choice(rows, i, key, cfg["release_direction"])
        if cue:
            return cue
    s=rows[i]["state"]
    for j in range(i-1,max(-1,i-16),-1):
        prior=rows[j]["state"]
        if s["score"]!=prior["score"] or s["active"]!=prior["active"] or s["possession"]!=prior["possession"] or s["mode"]!="normal":break
        tag=rows[j].get("target_comparison",{})
        if "options" not in tag:continue
        aim=rows[j]["reply"]
        if aim not in tag["options"]:break
        shirt=tag["options"][aim]
        if i==j+1:
            option=next((o for o in targets(s) if o["shirt"]==shirt and o["aim"]==aim),None)
            if option is None or key=="p":return None,None
            desc=f"You aimed for #{shirt}. Nearest opponent to the teammate is {option['gap']:.0f} m. p=short ground pass along that heading"
        elif (rows[j+1]["reply"]=="p" and all(r["reply"]==aim for r in rows[j+2:i])
                and held_key(s) is not None and windup([r["state"] for r in rows[j+1:i+1]],s["active"])):
            if key==aim:return None,None
            desc=f"You requested the short pass toward #{shirt}. {aim}=keep the chosen direction through contact"
        else:return None,None
        return desc+f" | {key}={keys_for(True,True,True)[key].replace('_',' ')}",dict(original=key,follows=j)
    event=opening(rows,i,key,cfg)
    return event if event else (None,None)


def read(rows,i,key,cfg):
    text,tag=existing_choice(rows,i,key,cfg)
    if tag is None and cfg.get("hard_defense_rl"):
        score = rows[i]["state"]["score"]
        if not cfg["hard_defense_rl"].get("while_trailing") or score[0] < score[1]:
            from hard_defense_rl import choice
            result = choice(rows, i, key)
            if result:
                return result
    if tag is None and cfg.get("pass_outlet"):
        from pass_outlet_offside import choice
        result = choice(rows, i, key, cfg["pass_outlet"])
        if result:
            return result
    if tag is None and cfg.get("restart_mark"):
        from restart_mark_runner import choice
        result=choice(rows,i,key,cfg["restart_mark"])
        if result:
            return result
    if tag is None and cfg.get("cover_loose_ball"):
        from loose_ball_keeper_cover import choice
        result=choice(rows,i,key)
        if result:
            return result
    if tag is None and cfg.get("restart_switch"):
        from restart_switch_choice import choice
        result=choice(rows,i,key,cfg["restart_switch"])
        if result:
            return result
    if tag is None and cfg.get("counterattack"):
        from counterattack_opening import choice
        result=choice(rows,i,key,cfg["counterattack"])
        if result:
            return result
    if tag is None and cfg.get("selected_keeper"):
        from selected_keeper_cover import choice
        result=choice(rows,i,key)
        if result:
            return result
    if tag is None and cfg.get("regain_outlet_timing"):
        if cfg.get("regain_outlet_threat"):
            from threatened_first_time_outlet import offer
            result=offer(rows,i,key,cfg["regain_outlet_threat"])
        else:
            from first_time_regain_outlet import choice
            result=choice(rows,i,key,cfg["regain_outlet_timing"])
        if (result and cfg.get("regain_outlet_loose_only") and result[1]["regain_outlet_timing"]=="start"
                and rows[i]["state"]["possession"][0]!=-1):
            result=None
        if result:
            return result
    if tag is None and cfg.get("defender_first"):
        if cfg.get("defender_first_lane"):
            from protect_keeper_position import choice
        else:
            from defender_before_keeper import choice
        result=choice(rows,i,key,cfg["defender_first"])
        if result:
            return result
    if tag is None and cfg.get("keeper_cover"):
        from cover_behind_keeper import choice
        result=choice(rows,i,key,cfg["keeper_cover"])
        if result:
            return result
    if tag is None and cfg.get("moving_receipt"):
        if cfg.get("moving_receipt_closing"):
            from closing_receiver_pressure import choice
            result=choice(rows,i,key)
        else:
            from receive_in_motion import choice
            result=choice(rows,i,key,cfg["moving_receipt"])
        if result:
            return result
    score=rows[i]["state"]["score"] if cfg.get("first_outlet_while_ahead") else None
    if tag is None and cfg.get("first_outlet") and (score is None or score[0]>score[1]):
        from first_outlet_under_pressure import choice
        result=choice(rows,i,key,cfg["first_outlet"])
        if result:
            return result
    if tag is None and cfg.get("space_before_pass"):
        from space_before_pass import choice
        result=choice(rows,i,key,cfg["space_before_pass"])
        if result:
            if cfg.get("space_before_pass_places"):
                from pass_receiver_place_cue import describe
                text,tag=result
                return describe(rows,i,text,tag),tag
            return result
    if tag is None and cfg.get("hard_first_touch"):
        from hard_first_touch import choice
        result = choice(rows, i, key, cfg["hard_first_touch"])
        if result and result[1]["kind"] not in cfg.get("skip_first_touch_kinds", ()):
            return result
    if tag is None and cfg.get("first_touch_danger"):
        from first_touch_danger import choice
        result=choice(rows,i,key,cfg["first_touch_danger"])
        if result:
            return result
    if (tag is None and cfg.get("receipt_outlet") and
            (not cfg["receipt_outlet"].get("at_nil_nil") or rows[i]["state"]["score"]==[0,0])):
        from receipt_outlet import choice
        result=choice(rows,i,key,cfg["receipt_outlet"])
        if result:
            if cfg.get("receipt_outlet_targets"):
                from receipt_destinations import describe_options
                text,tag=result
                return describe_options(rows,i,key,text,cfg["receipt_outlet_targets"]),tag
            if cfg.get("receipt_outlet_odds"):
                from receipt_outlet_odds import augment
                text,tag=result
                return augment(rows,i,key,text,cfg["receipt_outlet_odds"]),tag
            return result
    return text,tag


def prompt(cfg, tag, text):
    if "receipt_outlet" in tag:
        system = cfg["receipt_outlet_system"]
    elif "first_touch_danger" in tag:
        system = cfg["first_touch_danger_system"]
    elif "hard_first_touch" in tag:
        system = cfg["hard_first_touch_system"]
    elif "hard_defense_rl" in tag:
        system = cfg["hard_defense_rl_system"]
    elif "pass_outlet" in tag:
        system = cfg["pass_outlet_system"]
    elif "restart_mark" in tag:
        system=cfg["restart_mark_system"]
    elif "cover_loose_ball" in tag:
        system=cfg["cover_loose_ball_system"]
    elif "restart_switch" in tag:
        system=cfg["restart_switch_system"]
    elif "counterattack" in tag:
        system=cfg["counterattack_system"]
    elif "selected_keeper" in tag:
        system=cfg["selected_keeper_system"]
    elif "regain_outlet_timing" in tag:
        system=cfg["regain_outlet_timing_system"]
    elif "defender_first" in tag:
        system=cfg["defender_first_system"]
    elif "keeper_cover" in tag:
        system=cfg["keeper_cover_system"]
    elif "moving_receipt" in tag:
        system=cfg["moving_receipt_system"]
    elif "first_outlet" in tag:
        system=cfg["first_outlet_system"]
    elif "space_before_pass" in tag:
        system=cfg["space_before_pass_system"]
    elif "box_handoff" in tag:
        from box_receiver_handoff import CHALLENGE_SYSTEM, FORECAST_SYSTEM, PRESS_SYSTEM, SYSTEM
        offer, followup = (FORECAST_SYSTEM,CHALLENGE_SYSTEM) if tag.get("forecast") else (SYSTEM,PRESS_SYSTEM)
        system = offer if tag["box_handoff"]=="offer" else followup
    else:
        system = cfg["arrival_system"] if "arrival" in tag else cfg["system"]
    if any(k in tag for k in ("defender_first","keeper_cover","restart_mark")) and "w" in (tag["original"],tag["move"]):
        from defensive_switch import SWITCH_RULES
        from sampling_protocol import DELIBERATION
        system=system.replace(DELIBERATION,SWITCH_RULES+" "+DELIBERATION)
    return [dict(role="system",content=system),dict(role="user",content=text)]


def messages(game,i):
    rows=game["decisions"];cfg=game["features"]["passing_target_comparison"];tag=rows[i]["target_comparison"]
    text,expected=read(rows,i,tag["original"],cfg)
    assert tag==expected
    return prompt(cfg, tag, text)


def decide(game,i,choose):
    from protect_lead_pass import decide as usual
    features=game["features"].copy();cfg=features.pop("passing_target_comparison")
    key=usual(dict(game,features=features),i,choose)
    text,tag=read(game["decisions"],i,key,cfg)
    if not tag:return key
    game["decisions"][i]["target_comparison"]=tag
    return choose(prompt(cfg, tag, text))
