"""Qwen4 NVFP4 TP2 serving profile for the 256K experiment. Linux only."""
import argparse
import os
from pathlib import Path
import sys
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class Plan:
    mode: str
    resident: int
    index: int
    host_mib: int
    checkpoints: int
    spare: int
    bits: int


def available_pair_mib():
    """Use physical NVML indices only for an unambiguous TP2 pair."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0,1") != "0,1":
        return 0
    from serve.util.vram import free_mib
    return min(free_mib(i) or 0 for i in (0, 1))


def select(slots, free, *, force_ssd=False, pair_mib=0):
    """Sizes in MiB per machine except host_mib, the KV prefix per rank."""
    if force_ssd and slots != 12:
        raise ValueError("The forced NVFP4 SSD profile requires 12 slots")
    if slots not in (1, 8, 12):
        raise ValueError("Expected 1, 8 or 12 slots")
    checkpoints = 0 if slots == 12 else 128 * (slots + 1)
    if slots == 1:
        if free < 10240:
            raise ValueError("Less than 10 GiB of available memory")
        return Plan("gpu", 0, 0, 0, checkpoints, free - 6144, 0)

    resident, index = {8: (49152, 8), 12: (20480, 4)}[slots]
    # Allow room for mapped index rows on both ranks, the runtime and checkpoints.
    overhead = 3840 + 128 * slots + 20 * (34 - index) * slots + checkpoints
    guard = 4352
    after = free - overhead - 1440 * slots
    if slots == 12:
        # With a 2048-token prompt chunk, the ranks share immutable FP32
        # index tails. Reserve two private tails and round up to 31 GiB.
        after += (slots - 2) * 10 * 26
    if not force_ssd and after >= guard and (slots != 12 or free >= 31744):
        if slots == 12 and free >= 32256 and pair_mib >= 15744:
            # Moving 2 MiB of FP32 per layer to the shared host tail
            # costs one copy per slot plus the two private copies.
            extra = (slots + 2) * 10 * 2
            if after - extra >= guard:
                return Plan("ram", resident, 2, 0, checkpoints, after - extra, 12)
        return Plan("ram", resident, index, 0, checkpoints, after, 8 if slots == 12 else 12)

    # Keep scales and ten rotating prompt planes. A step covers 8192 tokens per slot.
    after = free - overhead - 160 * slots - 1440
    step = 20 * slots
    prefix = min(31 * step, (after - guard) // (2 * step) * step)
    if prefix < step:
        raise ValueError(f"Need at least {free - after + guard + 2 * step} MiB available for {slots} slots")
    return Plan("ssd", 20480, index, prefix, checkpoints, after - 2 * prefix, 8 if slots == 12 else 12)


def configuration(plan, slots, scratch):
    full_batch = slots == 12
    options = ["--gpu", "0,1", "--gpu-mode", "tensor", "--max-context", "262144",
               "--max-running", str(slots), "--kv", "nvfp4", "--spec", "8", "--prefill", "2048" if full_batch else "4096",
               "--vram-reserve-mib", "384", "--prompt-cache", "0" if full_batch else str(slots),
               "--checkpoint-pool-mib", str(plan.checkpoints)]
    knobs = dict(BKV_AUDIT=1, BKV_REQUIRED_SLOTS=slots)
    if full_batch:
        options += ["--expert-cache", "10240"]
        knobs.update(BKV_GROUP=1, BKV_RAM_GROW=1, BKV_ELASTIC_INDEX=1)
        if plan.mode == "ram":
            knobs.update(BKV_DIRECT_CUT=112, BKV_DIRECT_AUDIT=1)
        else:
            knobs.update(BKV_HOST_GROW=1)
            # Each step backs another 8192 positions in all slots. With just
            # one step on disk, shared LRU already handles most hot pages.
            steps = plan.host_mib // (20 * slots)
            if steps < 31:
                knobs.update(BKV_MAIN_NEURAL=1)
            if steps < 22:
                knobs.update(BKV_PF_LIMIT=2)
    if plan.mode != "gpu":
        knobs.update(BKV_INDEX_MIB=plan.index, BKV_BITS=plan.bits, BKV_FILTER=1, BKV_JOINT_BOUND=1, BKV_PACKED=3)
        options += ["--kv-resident", str(plan.resident)]
    if plan.mode == "ssd":
        if scratch is None or not scratch.is_dir():
            raise ValueError("Supply --scratch pointing to an existing directory on a suitable local SSD")
        knobs.update(BKV_CONTINUE_CHAT=1, BKV_SLOT_CACHE=1, BKV_WIDE=(slots - 1) // 4,
                     BKV_BANDS=0, BKV_BAND_SLOTS=slots, BKV_STAGING=1, BKV_DEPOT=1,
                     BKV_SNAPSHOT=2, BKV_PROMPT_LAYERS=10, BKV_PREFIX=1, BKV_HOST_MIB=plan.host_mib,
                     BKV_BORROW=1, BKV_KEEP_MIB=512, BKV_EXTRA_MIB=512, BKV_LANES=3,
                     V2_WARM=16, V2_PAGES=0, NN_HOT=0, LOOK_GUIDE=0, MISS_WORKSPACE=0,
                     V2_PIPELINE=1, KV_SHARE_POLL=1, KV_BULK_MIB=0, KV_PIN_QUEUE=0, KV_SLICES=0, KV_SPLIT_AT=0)
        options += ["--kv-disk", str(scratch.resolve()), "--exp", "kv_stage_mode=1"]
    return options, {k: str(v) for k, v in knobs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--slots", type=int, choices=[1, 8, 12], default=8)
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--scratch", type=Path, help="Directory for anonymous files if RAM is insufficient")
    parser.add_argument("--budget-mib", type=int, help="Lower the available RAM estimate for spill testing")
    parser.add_argument("--force-ssd", action="store_true",
                        help="Use the largest safe 12-slot RAM prefix and spill at least the last 8192 positions")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Invalid local port")
    free = next(int(s.split()[1]) // 1024 for s in Path("/proc/meminfo").read_text().splitlines()
                if s.startswith("MemAvailable:"))
    if args.budget_mib is not None:
        free = min(free, args.budget_mib)
    try:
        pair = available_pair_mib() if args.slots == 12 and not args.force_ssd else 0
        plan = select(args.slots, free, force_ssd=args.force_ssd, pair_mib=pair)
        print(plan, flush=True)
        if args.plan_only:
            return
        opts, knobs = configuration(plan, args.slots, args.scratch)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.api_key_file.is_file() or args.api_key_file.stat().st_mode & 0o077:
        parser.error("Use a private API key file with mode 0600")
    if not args.api_key_file.read_text().strip() or not args.model.is_file():
        parser.error("Expected a nonempty key and a local model")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("BKV_", "KV_", "V2_", "NN_")) and k not in ("LOOK_GUIDE", "MISS_WORKSPACE")}
    env.update(knobs, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONDONTWRITEBYTECODE="1")
    exe = str(ROOT / "bin/basalt")
    cmd = [exe, "serve", "--python", sys.executable, "--host", "127.0.0.1", "--port", str(args.port),
           "--api-key-file", str(args.api_key_file.resolve()), "--alias", "qwen4-35b-a3b", "--totals-file", "off",
           "--model", str(args.model.resolve()), *opts]
    os.umask(0o077)
    os.chdir(ROOT)
    os.execve(exe, cmd, env)


if __name__ == "__main__":
    main()
