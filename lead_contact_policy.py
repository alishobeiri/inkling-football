"""Offer Inkling a second view at an imminent contested first touch when leading."""
from lead_reception import SYSTEM as DIRECTION_SYSTEM,choice as direction_choice
from precontact_release import SYSTEM as BUTTON_SYSTEM,choice as button_choice
from outlet_pass_intent import pair


def menu(rows, index, key, config):
    if config["kind"]=="direction":
        system,offer=DIRECTION_SYSTEM,direction_choice(rows,index,key,config)
    elif config["kind"]=="button":
        system,offer=BUTTON_SYSTEM,button_choice(rows,index,key,config)
    else:
        raise ValueError("Unknown first-touch policy")
    if offer:
        text,tag=offer
        instruction = config.get("system",system)
        if config.get("include_scoreless") and rows[index]["state"]["score"] == [0, 0]:
            if "local_width_threshold_m" in config:
                from shot_preparation import metres
                if abs(metres(rows[index]["state"]["ball"])[1])>config["local_width_threshold_m"]:
                    return None
            if "opening_width_threshold_m" in config:
                from shot_preparation import metres
                plan = next((rows[j]["opening_contact_plan"] for j in range(index-1,-1,-1)
                             if "opening_contact_plan" in rows[j]),None)
                if plan is None:
                    width = abs(metres(rows[index]["state"]["ball"])[1])
                    plan = dict(use=width<=config["opening_width_threshold_m"],width_m=round(width,3))
                    rows[index]["opening_contact_plan"]=plan
                if not plan["use"]:
                    return None
            instruction = config["scoreless_system"]
        return pair(instruction,text),tag


def messages(game,index):
    rows=game["decisions"]
    config=game["features"]["lead_contact"]
    if saved:=rows[index].get("first_touch_control"):
        from first_touch_control import offer
        cfg=config["first_touch_control"]
        text,tag=offer(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(cfg["system"],text)
    if saved:=rows[index].get("contested_touch_direction"):
        from contested_touch_direction import offer
        cfg=config["contested_touch_direction"]
        text,tag=offer(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(cfg["system"],text)
    if saved:=rows[index].get("first_touch_escape_lane"):
        from first_touch_escape_lane import offer
        text,tag=offer(rows,index,saved["original"])
        assert tag==saved
        return pair(config["first_touch_escape_lane"]["system"],text)
    if saved:=rows[index].get("regain_match_read"):
        from regain_match_read import offer
        cfg=config["regain_match_read"]
        text,tag=offer(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(cfg["system"],text)
    if saved:=rows[index].get("first_progressive_regain"):
        from first_progressive_regain import offer
        cfg=config["first_progressive_regain"]
        text,tag=offer(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(cfg["system"],text)
    if saved:=rows[index].get("counterattack_assignment"):
        from counterattack_assignment import offer,instruction
        cfg=config["counterattack_assignment"]
        text,tag=offer(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(instruction(cfg,tag),text)
    if saved:=rows[index].get("secure_regain_pass"):
        from settled_regain_outlet import offer
        cfg=config["secure_regain_pass"]
        text,tag=offer(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(cfg["system"],text)
    if saved:=rows[index].get("second_defender"):
        from second_defender import consider
        cfg=config["second_defender"]
        text,tag=consider(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(cfg["system"],text)
    if saved:=rows[index].get("pass_delivery"):
        cfg=config["pass_delivery"]
        if "recipient_heads" in cfg:
            from pass_recipient_forecast import offer
        else:
            from pass_delivery_value import offer
        text,tag=offer(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(cfg["system"],text)
    if saved:=rows[index].get("recovery_example"):
        from recovery_examples import consider,instruction
        cfg=config["recovery_example"]
        text,tag=consider(rows,index,saved["original"],cfg)
        assert tag==saved
        return pair(instruction(cfg,tag,index),text)
    if saved:=rows[index].get("first_ground_pass_aim"):
        from first_ground_pass_aim import consider
        text,tag=consider(rows,index,saved["original"])
        assert tag==saved
        return pair(config["first_ground_pass_aim"]["system"],text)
    if saved:=rows[index].get("reception_pace"):
        from reception_pace import offer
        text,tag=offer(rows,index,saved["original"])
        assert tag==saved
        return pair(config["reception_pace"]["system"],text)
    if saved:=rows[index].get("forward_pass_value"):
        from forward_pass_value import SYSTEM,offer
        extra=config["forward_pass_value"]
        text,tag=offer(rows,index,extra)
        assert saved==tag
        return pair(extra.get("system",SYSTEM),text)
    if saved:=rows[index].get("early_ground_outlet"):
        from early_ground_outlet import offer
        extra=config["early_ground_outlet"]
        text,tag=offer(rows,index,saved["original"],extra)
        assert saved==tag
        return pair(extra["system"],text)
    if saved:=rows[index].get("crowded_warning"):
        from crowded_regain import choice
        text,tag=choice(rows,index,saved["original"],config["crowded_warning"])
        assert saved==tag
        return pair(config["crowded_warning"]["system"],text)
    saved=rows[index]["lead_contact"]
    prompt,tag=menu(rows,index,saved["original"],config)
    assert saved==tag
    return prompt


def decide(game,index,choose):
    features=game["features"].copy()
    cfg=features.pop("lead_contact")
    if "turnover_cover" in features:
        from turnover_duel import decide as incumbent
    elif "outlet_pass_intent" in features:
        from outlet_pass_intent import decide as incumbent
    elif "contested_sprint" in features:
        from sprint_contested_touch import decide as incumbent
    else:
        from passing_target_comparison import decide as incumbent
    key=incumbent(dict(game,features=features),index,choose)
    rows=game["decisions"]
    offer=menu(rows,index,key,cfg)
    if offer:
        prompt,tag=offer
        rows[index]["lead_contact"]=tag
        key=choose(prompt)
    if extra:=cfg.get("crowded_warning"):
        from crowded_regain import choice
        if update:=choice(rows,index,key,extra):
            text,tag=update
            rows[index]["crowded_warning"]=tag
            key=choose(pair(extra["system"],text))
    if early:=cfg.get("early_ground_outlet"):
        from early_ground_outlet import consider
        if update:=consider(game,index,key,early):
            text,tag=update
            rows[index]["early_ground_outlet"]=tag
            key=choose(pair(early["system"],text))
    if value:=cfg.get("forward_pass_value"):
        from forward_pass_value import SYSTEM,reconsider
        if update:=reconsider(game,index,key,value):
            text,tag=update
            rows[index]["forward_pass_value"]=tag
            key=choose(pair(value.get("system",SYSTEM),text))
    if pace:=cfg.get("reception_pace"):
        from reception_pace import offer as pace_offer
        if update:=pace_offer(rows,index,key):
            text,tag=update
            rows[index]["reception_pace"]=tag
            key=choose(pair(pace["system"],text))
    if aiming:=cfg.get("first_ground_pass_aim"):
        from first_ground_pass_aim import consider
        if update:=consider(rows,index,key):
            text,tag=update
            rows[index]["first_ground_pass_aim"]=tag
            key=choose(pair(aiming["system"],text))
    recovery=cfg.get("recovery_example")
    if recovery and (not recovery.get("only_while_clean") or rows[index]["state"]["score"][1]==0):
        from recovery_examples import consider,instruction
        if update:=consider(rows,index,key,recovery):
            text,tag=update
            rows[index]["recovery_example"]=tag
            key=choose(pair(instruction(recovery,tag,index),text))
    if delivery:=cfg.get("pass_delivery"):
        if "recipient_heads" in delivery:
            from pass_recipient_forecast import offer as delivery_offer
        else:
            from pass_delivery_value import offer as delivery_offer
        if update:=delivery_offer(rows,index,key,delivery):
            text,tag=update
            rows[index]["pass_delivery"]=tag
            key=choose(pair(delivery["system"],text))
    if support:=cfg.get("second_defender"):
        from second_defender import consider as support_choice
        if update:=support_choice(rows,index,key,support):
            text,tag=update
            rows[index]["second_defender"]=tag
            key=choose(pair(support["system"],text))
    if settled:=cfg.get("secure_regain_pass"):
        from settled_regain_outlet import offer as pass_after_regain
        if update:=pass_after_regain(rows,index,key,settled):
            text,tag=update
            rows[index]["secure_regain_pass"]=tag
            key=choose(pair(settled["system"],text))
    if assignment:=cfg.get("counterattack_assignment"):
        from counterattack_assignment import offer as defend_interception,instruction
        if update:=defend_interception(rows,index,key,assignment):
            text,tag=update
            rows[index]["counterattack_assignment"]=tag
            key=choose(pair(instruction(assignment,tag),text))
    if progressive:=cfg.get("first_progressive_regain"):
        from first_progressive_regain import offer as compare_first_outlet
        if update:=compare_first_outlet(rows,index,key,progressive):
            text,tag=update
            rows[index]["first_progressive_regain"]=tag
            key=choose(pair(progressive["system"],text))
    if match_read:=cfg.get("regain_match_read"):
        from regain_match_read import offer as compare_regain
        if update:=compare_regain(rows,index,key,match_read):
            text,tag=update
            rows[index]["regain_match_read"]=tag
            key=choose(pair(match_read["system"],text))
    if escape:=cfg.get("first_touch_escape_lane"):
        from first_touch_escape_lane import offer as compare_escape
        if update:=compare_escape(rows,index,key):
            text,tag=update
            rows[index]["first_touch_escape_lane"]=tag
            key=choose(pair(escape["system"],text))
    if direction:=cfg.get("contested_touch_direction"):
        from contested_touch_direction import offer as compare_movement
        if update:=compare_movement(rows,index,key,direction):
            text,tag=update
            rows[index]["contested_touch_direction"]=tag
            key=choose(pair(direction["system"],text))
    if control:=cfg.get("first_touch_control"):
        from first_touch_control import offer as compare_control
        if update:=compare_control(rows,index,key,control):
            text,tag=update
            rows[index]["first_touch_control"]=tag
            key=choose(pair(control["system"],text))
    return key
