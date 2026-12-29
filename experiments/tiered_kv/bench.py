"""Reproduce the grouped 256K workload, comparing complete token ID streams."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from launch import ROOT, available_pair_mib, select, configuration

sys.path.insert(0, str(ROOT))
from serve.engine.anonymous_kv import kv_files

LENGTH = 261880
GENERATE = 256


def digest(csv):
    return hashlib.sha256(csv.encode("ascii")).hexdigest()


def prompt(slot):
    bench = ROOT / "data/bench"
    pre, body, _ = [row.split(",") for row in (bench / "prefill.ids").read_text().splitlines()]
    if slot == 0:
        head = pre + ["6810", "7728", "12533", "9432"]
        tail = ["271"] + (bench / "prose.ids").read_text().strip().split(",")[3:]
    else:
        head = pre + ["1204", str(263 + slot), "417", "39100"]
        offset = 509 * slot % len(body)
        body = body[offset:] + body[:offset]
        tail = ["198"] + (bench / "conv.ids").read_text().strip().split(",")[3:]
    size = LENGTH - len(head) - len(tail)
    return ",".join(head + (body * (size // len(body) + 1))[:size] + tail)


def measure(proc, messages, slots, refs):
    streams = [[] for _ in messages]
    times = [[] for _ in messages]
    admitted = 0
    pp_ms = 0.
    finished = set()
    info = {}
    start = None
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        event = fields[0]
        if event == "INFO":
            info.update(item.split("=", 1) for item in fields[1:] if "=" in item)
        if event == "READY":
            expected = dict(batch_slots=str(slots), spec="8", spill_experts="0",
                            spill_total="10240", expert_slots="20480")
            if fields[1] != "262144" or any(info.get(k) != v for k, v in expected.items()):
                raise RuntimeError("Engine rejected the requested context, slots or full expert residency")
            start = time.monotonic()
            # Read replies while subsequent BGEN messages are still in flight.
            def send():
                proc.stdin.writelines(messages)
                proc.stdin.flush()
            threading.Thread(target=send, daemon=True).start()
        elif event == "BADM":
            if int(fields[1]) != admitted:
                raise RuntimeError("Unexpected slot admission order")
            admitted += 1
        elif event == "DONE":
            if int(fields[2]) != LENGTH or int(fields[14]) != LENGTH:
                raise RuntimeError("Expected a cold prompt")
            pp_ms += float(fields[3])
        elif event in ("T", "BT"):
            when = time.monotonic() - start
            slot = admitted if event == "T" else int(fields[1])
            ids = fields[1:] if event == "T" else fields[2:]
            streams[slot].extend(ids)
            times[slot].extend([when] * len(ids))
        elif event == "BDONE":
            if int(fields[2]) != GENERATE:
                raise RuntimeError("Short generation")
            finished.add(int(fields[1]))
            if len(finished) == len(streams):
                break
        elif event.startswith(("ERR", "BERR")):
            raise RuntimeError(line[:256])
    else:
        raise RuntimeError("Engine exited before all requests finished")
    if admitted != len(streams) or any(len(s) != GENERATE for s in streams):
        raise RuntimeError("Incomplete token streams")
    first = max(row[0] for row in times)
    last = min(row[-1] for row in times)
    joint = sum(first < t <= last for row in times for t in row)
    hashes = [digest(",".join(s)) for s in streams]
    return dict(active=len(streams), all_first_s=first, duration_s=time.monotonic() - start,
                prefill_tps=LENGTH * len(streams) * 1000 / pp_ms,
                joint_decode_tps=joint / (last - first) if last > first else None,
                output_hashes=hashes, exact=[h == r["output"] for h, r in zip(hashes, refs, strict=True)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--slots", type=int, default=1, choices=[1, 8, 12])
    p.add_argument("--active", type=int)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--budget-mib", type=int)
    p.add_argument("--force-ssd", action="store_true")
    args = p.parse_args()
    active = args.slots if args.active is None else args.active
    if not 1 <= active <= args.slots:
        p.error("--active must be between 1 and --slots")
    free = next(int(s.split()[1]) // 1024 for s in Path("/proc/meminfo").read_text().splitlines()
                if s.startswith("MemAvailable:"))
    pair = available_pair_mib() if args.slots == 12 and not args.force_ssd else 0
    budget = free if args.budget_mib is None else min(free, args.budget_mib)
    plan = select(args.slots, budget, force_ssd=args.force_ssd, pair_mib=pair)
    opts, knobs = configuration(plan, args.slots, args.scratch)
    opts[opts.index("--prompt-cache") + 1] = "0"
    # Keep the prompt chunk and sampling identical to the stock v0.12.0 runs.
    opts[opts.index("--prefill") + 1] = "2048"
    opts[opts.index("--checkpoint-pool-mib") + 1] = "0"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KV_", "BKV_", "V2_", "NN_"))
           and k not in ("LOOK_GUIDE", "MISS_WORKSPACE")}
    env.update(knobs, BKV_GROUP="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    cmd = [str(ROOT / "bin/basalt"), "--serve", "--model", str(args.model.resolve()), *opts]
    refs = json.loads(Path(__file__).with_name("reference-v012.json").read_text())["streams"][:active]
    messages = []
    for i, ref in enumerate(refs):
        text = prompt(i)
        if digest(text) != ref["input"]:
            raise RuntimeError("Input fixture changed")
        more = "more=1 " if i + 1 < active else ""
        messages.append(f"BGEN {i} {GENERATE} temperature=0 logit_bias=248044:-100,248046:-100 {more}{text}\n")
    with tempfile.TemporaryFile(mode="w+t") as log, kv_files(cmd, env) as launch:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                cwd=ROOT, text=True, **launch)
        timer = threading.Timer(1200, proc.kill)
        timer.start()
        try:
            result = measure(proc, messages, args.slots, refs)
            proc.stdin.write("QUIT\n")
            proc.stdin.close()
            if proc.wait(timeout=35):
                raise RuntimeError("Engine shutdown failed")
        except BaseException:
            proc.kill()
            proc.wait()
            log.seek(0)
            print(log.read()[-1500:], file=sys.stderr)
            raise
        finally:
            timer.cancel()
        log.seek(0)
        audits = [s for s in log if "EXPERT_AUDIT" in s]
        if not audits or any("rank0=10240 rank1=10240 expected=10240" not in s for s in audits):
            raise RuntimeError("Failed GPU residency audit")
        if active == 12 and not any("phase=batch width=12 mask=fff " in line for line in audits):
            raise RuntimeError("No simultaneous 12-way decode observed")
    print(json.dumps(dict(mode=plan.mode, index_bits=plan.bits, host_mib=plan.host_mib, expert_audits=len(audits), **result), indent=2))
    if not all(result["exact"]):
        sys.exit("Output differs from the recorded baseline")


if __name__ == "__main__":
    main()
