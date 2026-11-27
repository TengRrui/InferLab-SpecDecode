"""Phase 4 request-level profiling and same-device paired experiments."""

import argparse
import gc
import itertools
import json
import os
import random
import time
from functools import lru_cache
from pathlib import Path

import torch

from scripts.phase2 import CUDA, DRAFT, ROOT, TARGET, load_model, load_target, local_tokenizer, tensor_placement
from scripts.phase3 import EOS, LIMIT, clean_name, diagnose, hardware, now, read_lines, round_totals, save
from src.awq_reduction import single_split_awq
from src.bench_decode import decode


OUT = ROOT / "results/phase4"
FRESH = ROOT / "data/phase4/final-inputs.jsonl"
P3 = ROOT / "results/phase3"
K = 2
CAP = 32
REPEATS = 6
# Examples are selected only from the completed phase 3 corpus.
EXAMPLES = [
    ("faster", "holdout-code-128", "fixed", False),
    ("similar", "holdout-qa-512", "fixed", False),
    ("slower", "holdout-qa-128", "natural", False),
    ("longer-request", "holdout-code-512", "fixed", False),
    ("policy", "holdout-code-512", "fixed", True),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def adaptive_policy():
    return read(P3/"policy.json")["parameters"]


def write_row(path, row):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=f)


def known_inputs():
    return {r["id"]: r for r in read_lines(ROOT / "data/phase3/inputs.jsonl")}


def location(model):
    return {k: tensor_placement(v) for k,v in (("parameters", model.parameters()), ("buffers", model.buffers()))}


class Models:
    def __init__(self, stage):
        self.target, info = load_target()
        self.draft = None
        self.active = False
        write_row(OUT/"loads.jsonl", {"stage":stage, "time":now(), "pid":os.getpid(),
                  "gpu":hardware(), "target":info, "draft_loaded":False})
        self.stage = stage

    def place(self, active):
        if self.active == active:
            return
        torch.cuda.synchronize()
        if self.draft is None:
            self.draft = load_model(DRAFT, CUDA, torch.bfloat16)
        else:
            self.draft.to(CUDA if active else torch.device("cpu"))
        self.active = active
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        write_row(OUT/"loads.jsonl", {
            "stage":self.stage, "time":now(), "pid":os.getpid(), "draft_on_gpu":active,
            "draft_tensors":location(self.draft), "allocated_bytes":torch.cuda.memory_allocated(), "gpu":hardware(),
        })


def run(models, case, mode, variant, *, cap, k=K, adaptive=False, **options):
    direct = variant == "target"
    policy = adaptive_policy() if adaptive and not direct else None
    if variant == "new":
        options["skip_known_rejection"] = True
    return decode(models.target, None if direct else models.draft, case["input_ids"],
                  max_new_tokens=cap, eos_ids=EOS if mode=="natural" else [], k=0 if direct else k,
                  policy=policy, **options)


def timed(models, case, mode, variant, *, cap, k=K, adaptive=False):
    models.place(variant != "target")
    # All arms receive the same warm-up length and a fresh request KV. Transfers are outside the timer.
    run(models, case, mode, variant, cap=min(3,cap), k=k, adaptive=adaptive)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = run(models, case, mode, variant, cap=cap, k=k, adaptive=adaptive)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    return {"output_ids":result["output_ids"], "seconds":elapsed, "tokens_per_s":len(result["output_ids"])/elapsed,
            "first_round":result["rounds"][0], "peak_bytes":torch.cuda.max_memory_allocated(),
            "reserved_bytes":torch.cuda.max_memory_reserved(), "stop":result["stop_reason"], **round_totals(result)}


@torch.inference_mode()
def discovery():
    models = Models("discovery")
    previous = known_inputs()
    path = OUT/"discovery-wall.jsonl"
    done = {(r["example"],r["method"],r["repeat"]) for r in read_lines(path)}
    for i,(label,identity,mode,adaptive) in enumerate(EXAMPLES):
        case = previous[identity]
        ref = read(clean_name(case,mode))
        assert case["input_ids"] == ref["input_ids"]
        for rep in range(3):
            methods = ["old","target"] if (i+rep)%2 else ["target","old"]
            for method in methods:
                if (label,method,rep+1) in done:
                    continue
                result = timed(models, case, mode, method, cap=LIMIT[mode], adaptive=adaptive)
                row = dict(example=label,input_id=identity,mode=mode,adaptive=adaptive,repeat=rep+1,
                           method=method,matched=result["output_ids"]==ref["output_ids"],**result)
                write_row(path,row)
                print(label, method, rep+1, row["matched"], round(row["seconds"],3),flush=True)


@torch.inference_mode()
def event_samples(variant):
    models=Models(f"events-{variant}")
    models.place(True)
    previous=known_inputs()
    path=OUT/f"events-{variant}.jsonl"
    complete={(r["example"],r["repeat"]) for r in read_lines(path)}
    for label,identity,mode,adaptive in EXAMPLES:
        case=previous[identity]
        run(models,case,mode,variant,cap=LIMIT[mode],adaptive=adaptive)
        for rep in (1,2,3):
            if (label,rep) in complete:
                continue
            torch.cuda.synchronize()
            start=time.perf_counter()
            result=run(models,case,mode,variant,cap=LIMIT[mode],adaptive=adaptive,profile=True)
            torch.cuda.synchronize()
            secs=time.perf_counter()-start
            row={"example":label,"input_id":identity,"repeat":rep,"method":variant,"event_pass_seconds":secs,
                 "matches_target":result["output_ids"]==read(clean_name(case,mode))["output_ids"],**result}
            write_row(path,row)
            f=result["rounds"][0]
            print(label,rep,"first draft+verify ms",round(f["draft_ms"]+f["verify_ms"],2),"request s",round(secs,3),flush=True)


@torch.inference_mode()
def traces(variant):
    from scripts.phase4_trace import trace_request

    models = Models(f"trace-{variant}")
    models.place(True)
    previous = known_inputs()
    folder = OUT/"timelines"
    folder.mkdir(exist_ok=True)
    for label,identity,mode,adaptive in EXAMPLES:
        case=previous[identity]
        assert case["input_ids"]==read(clean_name(case,mode))["input_ids"]
        # Avoid mixing kernel compilation or model loading into the capture.
        run(models,case,mode,variant,cap=LIMIT[mode],adaptive=adaptive)
        for kineto in ([False,True] if label=="slower" else [False]):
            tag=f"{variant}-{label}" + ("-ops" if kineto else "")
            result,_=trace_request(models.target,models.draft,case["input_ids"],max_new_tokens=LIMIT[mode],
                eos_ids=EOS if mode=="natural" else [],k=K,policy=adaptive_policy() if adaptive else None,
                options={"skip_known_rejection":True} if variant=="new" else {},output_dir=folder,label=tag,kineto=kineto)
            output=result["output_ids"]
            receipt={"example":label,"variant":variant,"case_id":identity,"mode":mode,"limit":LIMIT[mode],
                     "kineto":kineto,"input_tokens":len(case["input_ids"]),"output_ids":output,
                     "matched_reference":output==read(clean_name(case,mode))["output_ids"],"rounds":len(result["rounds"])}
            save(folder/f"{tag}-receipt.json",receipt)
            print("trace",tag,receipt["rounds"],receipt["matched_reference"],flush=True)


@torch.inference_mode()
def paired_examples():
    """Cross-check the two profiled first-rejection cases on the uninstrumented wall clock."""
    from scripts.phase4_trace import trace_request

    models = Models("paired-examples")
    examples = known_inputs()
    path = OUT / "paired-examples.jsonl"
    done = {(r["example"],r["repeat"],r["method"]) for r in read_lines(path)}
    orders = list(itertools.permutations(("old","new","target")))
    for repeat in range(len(orders)):
        pair = [e for e in EXAMPLES if e[0] in ("slower", "longer-request")]
        if repeat % 2:
            pair.reverse()
        for label, identity, mode, _ in pair:
            case = examples[identity]
            ref = read(clean_name(case,mode))
            order = orders[(repeat+int(label=="longer-request")) % len(orders)]
            for slot,method in enumerate(order,1):
                if (label,repeat+1,method) in done:
                    continue
                result = timed(models,case,mode,method,cap=LIMIT[mode])
                matched = result["output_ids"]==ref["output_ids"]
                write_row(path,dict(example=label,input_id=identity,mode=mode,repeat=repeat+1,method=method,
                                    order=slot,matched=matched,**result))
                print(label,repeat+1,method,round(result["seconds"],3),matched,flush=True)
                if not matched:
                    raise RuntimeError(f"Representative example changed output: {identity}")

    models.place(True)
    case = examples["holdout-qa-128"]
    run(models,case,"natural","new",cap=LIMIT["natural"])
    folder = OUT/"timelines"
    tag = "new-slower-first-ops"
    result, report = trace_request(models.target,models.draft,case["input_ids"],max_new_tokens=LIMIT["natural"],
                    eos_ids=EOS,k=K,options={"skip_known_rejection":True},output_dir=folder,
                    label=tag,kineto=True,kineto_first_round=True)
    assert report["kineto"]["round"]==1 and result["output_ids"]==read(clean_name(case,"natural"))["output_ids"]
    save(folder/f"{tag}-receipt.json",{"case_id":case["id"],"output_ids":result["output_ids"],
                                      "matched_reference":True,"kineto":report["kineto"]})


def fresh_cases():
    rows = read_lines(FRESH)
    if len(rows)!=12 or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Generate the twelve distinct phase 4 prompts with the inputs command first")
    return rows


@torch.inference_mode()
def oracle():
    # This process never loads a draft. The ordinary HF greedy path supplies the complete ID oracle.
    models = Models("clean-target")
    folder = OUT/"oracle"
    folder.mkdir(exist_ok=True)
    for c in fresh_cases():
        ids = torch.tensor([c["input_ids"]],device=CUDA)
        mask = torch.ones_like(ids)
        out = models.target.generate(input_ids=ids,attention_mask=mask,do_sample=False,num_beams=1,
            max_new_tokens=CAP,eos_token_id=EOS,pad_token_id=151643,use_cache=True,
            temperature=None,top_k=None,top_p=None)
        expected = out[0,ids.shape[1]:].tolist()
        del ids,mask,out
        direct = timed(models,c,"natural","target",cap=CAP)
        receipt = dict(input_id=c["id"],input_ids=c["input_ids"],expected=expected,
                       direct_ids=direct["output_ids"],match=expected==direct["output_ids"],
                       peak_bytes=direct["peak_bytes"],clean_target_seconds=direct["seconds"],
                       max_new_tokens=CAP,stop=direct["stop"],draft_loaded=False,pid=os.getpid())
        save(folder/f"{c['id']}.json",receipt)
        print("oracle",c["id"],len(expected),receipt["match"],flush=True)
        if not receipt["match"]:
            raise RuntimeError(f"Direct target and HF greedy disagree on {c['id']}")


@torch.inference_mode()
def regression():
    models = Models("regression")
    models.place(True)
    previous = known_inputs()
    trials = [r for r in read_lines(P3/"trials.jsonl") if r["stage"]=="holdout" and r["repeat"]==1]
    records = []
    for trial in trials:
        method = trial["method"]
        if not method.startswith("bf16-k"):
            continue
        # Cover all phase 3 K=2 inputs, all tested K on a prompt with first-position
        # rejection, and all K on an initial match.
        if trial["k"]!=K and trial["input_id"] not in ("holdout-qa-128","holdout-code-128"):
            continue
        c=previous[trial["input_id"]]
        ref=read(clean_name(c,trial["mode"]))
        assert ref["input_ids"]==c["input_ids"]
        old,new=[run(models,c,trial["mode"],m,cap=trial["limit"],k=trial["k"]) for m in ("old","new")]
        row={"input_id":c["id"],"k":trial["k"],"mode":trial["mode"],
             "expected":ref["output_ids"],"phase3_ids":trial["output_ids"],
             "old_ids":old["output_ids"],"new_ids":new["output_ids"],
             "old_equals_phase3":old["output_ids"]==trial["output_ids"],
             "new_equals_old":new["output_ids"]==old["output_ids"],
             "new_equals_target":new["output_ids"]==ref["output_ids"],
             "old_first":old["rounds"][0],"new_first":new["rounds"][0]}
        records.append(row)
        save(OUT/"regression.json",records)
        print("regression",c["id"],trial["mode"],method,row["new_equals_old"],row["new_equals_target"],flush=True)
        if not row["new_equals_old"] or not row["old_equals_phase3"]:
            raise RuntimeError("Regression changed the historical speculative sequence; see regression.json")


@torch.inference_mode()
def bench():
    batch = fresh_cases()
    methods = ("old","new","target")
    orders = list(itertools.permutations(methods))
    assert len(orders)==REPEATS
    matrix = []
    for repeat in range(REPEATS):
        indices = list(range(len(batch)))
        random.Random(4217+repeat).shuffle(indices)
        for i in indices:
            case=batch[i]
            order=orders[(i+repeat)%len(orders)]
            matrix.extend((repeat+1,case,m,slot) for slot,m in enumerate(order,1))
    save(OUT/"protocol.json",{"batch":1,"cap":CAP,"eos":EOS,"greedy":True,"thinking":False,"k":K,
         "draft":"Qwen3-0.6B BF16; GPU for both speculative arms","target":str(TARGET),
         "awq_split_k_iters":1,"cache":"fresh DynamicCache per request","repeats":REPEATS,"corpus":str(FRESH),
         "warmup":"same input, up to three output tokens before every timing",
         "clock":"synchronized perf_counter with markers, profiler and per-round CUDA events off",
         "schedule":[[rep,c["id"],m,slot] for rep,c,m,slot in matrix]})
    models=Models("final")
    path=OUT/"timings.jsonl"
    rows={(r["repeat"],r["input_id"],r["method"]):r for r in read_lines(path)}
    references={c["id"]:read(OUT/"oracle"/f"{c['id']}.json") for c in batch}
    for rep,c,m,slot in matrix:
        key=(rep,c["id"],m)
        if key in rows:
            continue
        ref=references[c["id"]]
        assert ref["input_ids"]==c["input_ids"] and ref["match"]
        result=timed(models,c,"natural",m,cap=CAP)
        row=dict(time=now(),repeat=rep,input_id=c["id"],input_tokens=len(c["input_ids"]),task=c["task"],
                 method=m,order=slot,matched=result["output_ids"]==ref["expected"],**result)
        rows[key]=row
        write_row(path,row)
        print("final",rep,c["id"],m,round(result["seconds"],3),row["matched"],flush=True)
        if m=="target" and not row["matched"]:
            raise RuntimeError("Original direct path differs from the clean target receipt")
        old=rows.get((rep,c["id"],"old"))
        new=rows.get((rep,c["id"],"new"))
        if old and new and old["output_ids"]!=new["output_ids"]:
            raise RuntimeError(f"Old and new diverged on {c['id']} at repetition {rep}")
    # Diagnose outside all official timing cells. Each distinct divergent sequence gets a replay.
    folder=OUT/"final-divergences"
    for c in batch:
        mismatches={tuple(r["output_ids"]):r for r in rows.values()
                    if r["input_id"]==c["id"] and r["method"]=="old" and not r["matched"]}
        for j,(observed,r) in enumerate(mismatches.items(),1):
            folder.mkdir(exist_ok=True)
            models.place(True)
            path=folder/f"{c['id']}-{j}.json"
            diagnosis=diagnose(models.target,models.draft,c,"natural",K,None,references[c["id"]]["expected"],
                               list(observed),path,r["k_by_round"],max_new_tokens=CAP)
            print("diagnosis",c["id"],diagnosis,flush=True)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["discovery","events-old","events-new","trace-old","trace-new","paired-examples","oracle","regress","bench","audit","inputs","report","single"])
    parser.add_argument("--variant",choices=["old","new","target"],default="old")
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--prompt")
    input_group.add_argument("--input-id",help="Replay the stored IDs of a phase 3 or 4 prompt")
    parser.add_argument("--k",type=int,choices=(1,2,4,8),default=K)
    parser.add_argument("--max-new-tokens",type=int,default=CAP)
    parser.add_argument("--run-name",help="Store a fresh timing run under results/phase4/repeats/NAME")
    args = parser.parse_args()
    if args.run_name:
        name = args.run_name
        if args.stage not in ("oracle","bench","report") or Path(name).name != name or name in (".",".."):
            parser.error("--run-name expects a single directory name with oracle, bench, or report")
        OUT = OUT/"repeats"/name
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage=="audit":
        import runpy
        runpy.run_module("scripts.phase4_audit",run_name="__main__")
    elif args.stage=="inputs":
        from scripts.phase4_inputs import main as prepare
        prepare()
    elif args.stage=="report":
        from scripts.phase4_report import report
        report(OUT)
    else:
        with single_split_awq(), torch.inference_mode():
            if args.stage=="discovery":
                discovery()
            elif args.stage.startswith("events-"):
                event_samples(args.stage.split("-")[1])
            elif args.stage.startswith("trace-"):
                traces(args.stage.split("-")[1])
            elif args.stage=="paired-examples":
                paired_examples()
            elif args.stage=="oracle":
                oracle()
            elif args.stage=="regress":
                regression()
            elif args.stage=="single":
                if not (args.prompt or args.input_id) or args.max_new_tokens<=0:
                    parser.error("single requires --prompt or --input-id and a positive output cap")
                tok=local_tokenizer(TARGET)
                if args.input_id:
                    stored = known_inputs()
                    stored.update({c["id"]:c for c in fresh_cases()})
                    if args.input_id not in stored:
                        parser.error(f"Unknown input ID: {args.input_id}")
                    ids = stored[args.input_id]["input_ids"]
                else:
                    ids=tok.apply_chat_template([{"role":"user","content":args.prompt}],tokenize=True,
                                                add_generation_prompt=True,enable_thinking=False)
                models=Models("single")
                models.place(args.variant!="target")
                result=run(models,{"input_ids":ids},"natural",args.variant,cap=args.max_new_tokens,k=args.k)
                print(json.dumps({"method":args.variant,"ids":result["output_ids"],
                      "text":tok.decode(result["output_ids"],skip_special_tokens=True),
                      "first_round":result["rounds"][0]},ensure_ascii=False))
            else:
                bench()


if __name__=="__main__":
    main()
