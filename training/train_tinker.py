"""Fit an Inkling 2 Mini adapter to football actions from a specified teacher."""

import argparse
from collections import Counter, defaultdict
import json
import random
from pathlib import Path

import tinker
from dotenv import load_dotenv
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input, training_example_to_tinker_model_input_and_weights

from match_store import after, load_match, save
from player_context import KEY_VIEWS, messages_at


MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def examples(run):
    seen = set()
    for path in sorted(run.glob("round-*/match-*.json")):
        match = load_match(path)
        decisions = match["decisions"]
        for i, row in enumerate(decisions):
            if after(match, i)["score"][0] <= row["state"]["score"][0]:
                continue
            for j in range(max(0, i-5), i+1):
                step = decisions[j]
                if step.get("cover_pass_behind_presser"):
                    from pass_lane_defense import requests
                    pairs = requests(step["cover_pass_behind_presser"])
                    if step.get("box_entry_read"):
                        pairs.append((messages_at(match,j),step["reply"]))
                else:
                    target = step["reply"] if match["view"] in KEY_VIEWS else step["action"]
                    pairs = [(messages_at(match,j),target)]
                for prompt,target in pairs:
                    messages = [*prompt,{"role":"assistant","content":target}]
                    key = json.dumps(messages)
                    if key not in seen:
                        seen.add(key)
                        yield messages


def datum(renderer, messages):
    # Historical assistant decisions are prompt context. Supervise only the selected action.
    prefix = chat.MessageList.from_openai_chat_dicts(messages[:-1]).messages
    context_only = chat.MessageMetadata(training_metadata=chat.TrainingMetadata(0.0, False))
    history = [message.copy(message_metadata=context_only) for message in prefix]
    target = chat.MessageList.from_openai_chat_dicts(messages[-1:]).messages
    rendered, = renderer.render_for_sft(history + target)
    model_input, weights = training_example_to_tinker_model_input_and_weights(rendered)
    tokens = model_input.to_ints()
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens[:-1]), loss_fn_inputs={
        "target_tokens": tinker.TensorData(data=tokens[1:], dtype="int64", shape=[len(tokens)-1]),
        "weights": tinker.TensorData(data=weights[1:], dtype="float32", shape=[len(tokens)-1]),
    })


def branch_records(folder):
    votes = defaultdict(Counter)
    evidence = []
    for seed in range(42,70):
        record = json.loads((folder / f"seed-{seed}.json").read_text())
        if record["seed"] != seed:
            raise ValueError(f"Unexpected seed in {folder}")
        per_seed = defaultdict(Counter)
        for example in record["examples"]:
            rewards = example["returns"]
            best = [key for key in rewards if rewards[key] == max(rewards.values())]
            if best != [example["target"]] or min(rewards.values()) == max(rewards.values()):
                raise ValueError("Expected a uniquely better action in this simulator snapshot")
            per_seed[json.dumps(example["prompt"])][best[0]] += 1
        # Numerous nearby frames in the same scoring move cannot outvote other matches.
        for prompt, counts in per_seed.items():
            leaders = [k for k in counts if counts[k] == max(counts.values())]
            if len(leaders) == 1:
                votes[prompt][leaders[0]] += 1
        evidence.append(dict(seed=seed,tested=record["checked"],missing=record["missing"],
                             decisive=len(record["examples"])))
    records = []
    for prompt,counts in sorted(votes.items()):
        leaders = [k for k in counts if counts[k] == max(counts.values())]
        if len(leaders) == 1:
            records.append(json.loads(prompt)+[{"role":"assistant","content":leaders[0]}])
    return records, evidence


def action_datum(renderer, messages):
    # Match the effort-zero sampler prefix exactly and apply loss only to its one action token.
    spans, _ = renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts(messages[:-1]))
    tokens = token_spans_to_tinker_model_input(spans).to_ints()
    tokens.extend(renderer.tokenizer.encode_special(k) for k in ("message_model","content_text"))
    target = renderer.tokenizer.encode_ordinary(messages[-1]["content"])
    if len(target) != 1:
        raise ValueError("The teacher must choose one native action token")
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens),loss_fn_inputs={
        "target_tokens":tinker.TensorData(data=tokens[1:]+target,dtype="int64",shape=[len(tokens)]),
        "weights":tinker.TensorData(data=[0.]*(len(tokens)-1)+[1.],dtype="float32",shape=[len(tokens)])})


def train(data, output, model, epochs=1, batch_size=8, save_training_state=False):
    service = tinker.ServiceClient()
    client = service.create_lora_training_client(base_model=model, rank=8, seed=42).result()
    for epoch in range(epochs):
        for offset in range(0, len(data), batch_size):
            batch = data[offset:offset+batch_size]
            forward = client.forward_backward(batch, "cross_entropy")
            optim = client.optim_step(tinker.AdamParams(learning_rate=0.0001))
            forward.result()
            optim.result()
            print(f"Epoch {epoch+1} trained {offset+len(batch)}/{len(data)} examples", flush=True)
    if save_training_state:
        state = client.save_state("football",ttl_seconds=7*24*3600).result()
        (output.parent / "training-checkpoint.txt").write_text(state.path + "\n")
    checkpoint = client.save_weights_for_sampler("football",ttl_seconds=7*24*3600).result()
    output.write_text(checkpoint.path + "\n")
    print(checkpoint.path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-examples", type=int, default=128)
    parser.add_argument("--branches", type=Path, help="Folder of simulator-labeled development examples")
    parser.add_argument("--demonstrations",type=Path,help="Rendered decision and teacher action examples")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--save-training-state",action="store_true",help="Save resumable weights for later goal-based updates")
    parser.add_argument("--check-data", action="store_true", help="Render and validate examples locally")
    args = parser.parse_args()
    if min(args.max_examples,args.batch_size)<1 or (args.branches and args.demonstrations):
        parser.error("Use positive sizes and a single source of supervision.")
    load_dotenv(Path(__file__).resolve().parent / ".env")
    evidence = []
    if args.demonstrations:
        records=json.loads(args.demonstrations.read_text())
    elif args.branches:
        records,evidence = branch_records(args.branches)
    else:
        records = list(examples(args.run))
    random.Random(42).shuffle(records)
    renderer = renderers.Inkling2(effort=0.0)
    selected = records[:args.max_examples]
    build = action_datum if args.branches or args.demonstrations else datum
    data = [build(renderer, record) for record in selected]
    if not data:
        parser.exit(1, "No goals in these match traces. Collect scoring episodes first.\n")
    print(f"Prepared {len(data)} supervised action examples", flush=True)
    if not args.check_data:
        checkpoint_file = args.run / "sampler-checkpoint.txt"
        if checkpoint_file.exists():
            parser.exit(1, f"Already trained. See {checkpoint_file}\n")
        if args.branches:
            save(args.run / "training-set.json", dict(model=args.model,evidence=evidence,examples=selected,
                 objective="cross entropy solely on the winning action token",epochs=1,rank=8))
        if args.demonstrations:
            save(args.run/"training-set.json",dict(model=args.model,examples=selected,
                 objective="cross entropy on one demonstrated native action",epochs=1,rank=8,batch_size=args.batch_size))
        train(data, checkpoint_file, args.model,batch_size=args.batch_size,save_training_state=args.save_training_state)
