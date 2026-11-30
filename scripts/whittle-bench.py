#!/usr/bin/env python3
"""Whittle on this fork, on any Apple-silicon Mac: a parity check, then llama-bench's numbers, as a
summary and as CSV rows.

    cmake -B build && cmake --build build --config Release -j --target llama-bench llama-whittle-logits   # once
    python3 scripts/whittle-bench.py --model whittle-9b-WTG2_0.gguf --smoke          # minutes, battery is fine
    python3 scripts/whittle-bench.py --model whittle-9b-WTG2_0.gguf                  # ~20 min, on mains
    python3 scripts/whittle-bench.py --model whittle-9b-WTG2_0.gguf --baseline Qwen3.5-9B-BF16.gguf   # + the model it came from

What it runs:

- parity: every position's logits over a fixed text (llama-whittle-logits --dump, on the GPU), against
  scripts/whittle-bench-refs/<model sha256[:12]>.json: the dump's sha256 (equal = bit-identical logits)
  and argmax agreement. Then the same text a token at a time (--step: the decode kernels and single-token
  attention), gated against the reference's own step run, else the Whittle engine's argmax over the same
  text (which the reference also holds; the engine's dump is token by token).
- bench (llama-bench -fa 1 -ngl 99, on mains): tg128 and pp512; time to first token at 128, 512, 1,024
  and 4,096 prompt tokens (llama-bench -p P -n 0); decode at depth 4k (--full, as whittle-engine's benches:
  time to first token at 16k and 32k, decode at 16k, 32k and 64k); the
  process's peak memory at a new chat and at 4k; and, with macmon (brew install macmon; required unless
  --no-energy), energy per token over a 1,024-token decode from a new chat (llama-bench -p 0 -n 1024), the
  headline measurement of the Mac energy protocol (whittle-engine tools/mac_energy/run_suite.sh), on every
  basis: CPU + GPU, CPU + GPU + ANE, with DRAM, with DRAM and DCS, the Mac's system power and the power
  supply's input. CPU + GPU and with DRAM are the headline bases; system power and the supply's input are
  supporting data, counted only with the battery not charging (connect the charger straight to the Mac, no
  USB-C hub or dock: through one, dc_in_power has read bogus). Each model in turn; the GPU cools below 50 C
  before every measurement when macmon is there.

Prompt sets and drafting are not run here: there is no second prompt runner in this fork. The protocol's prompt
sets (4 copy-heavy, 8 everyday, 4 coding-agent prompts, thinking off, greedy, 256 tokens a prompt) run for a GGUF
of this fork through whittle-engine's shared driver, with this fork's llama-server:

    python3 tools/device_bench/tg_device_bench.py --backend llama-server \
        --server <this fork>/build/bin/llama-server --server-arms plain,mtp1 \
        --model whittle-9b-WTG2_0.gguf --model-id whittle-ternary-9b --out <dir>

Drafting here is --spec-type draft-mtp with 1 draft (mtp1); 2 drafts are no faster than none on this fork, so
the protocol's arms for it are plain and mtp1.

The bench refuses to start on battery or in Low Power Mode (it caps the GPU's clock). With macmon, an
idle-power check before each model's measurements and before its energy run flags them BUSY when
something else is loading the Mac (kept out of the CSVs), and names the processes using the most CPU. A
measurement that fails (decode at 32k out of GPU memory on an 8 GB Mac, say) is reported as not
measured, and the rest carries on.

Results land in whittle_bench_<Mac>_<date>/: results.json, summary.md, and csv/ (throughput, ttft, energy,
memory, one row per number, and device.csv, this Mac's spec). The columns are
the Whittle engine's benches' (whittle-engine tools/bench_csv.py), so rows from both append to one table.
"""

import argparse
import getpass
import csv
import datetime
import hashlib
import json
import platform
import re
import shutil
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# where the Whittle models live: $WHITTLE_MODELS, else ~/models/whittle (the folder the docs download into)
MODELS = Path(os.environ.get("WHITTLE_MODELS") or "~/models/whittle").expanduser()
DEFAULT_MODEL = MODELS / "whittle-9b-WTG2_0.gguf"
REFS = Path(__file__).resolve().parent / "whittle-bench-refs"
# the Whittle engine's parity text (whittle-engine tools/device_bench/tg_device_bench.py), so the two compare
DUMP_TEXT = ("The quick brown fox jumps over the lazy dog. In computer science, a hash table is a data "
             "structure that implements an associative array, also called a dictionary or simply map; an "
             "associative array is an abstract data type that maps keys to values. A hash table uses a hash "
             "function to compute an index, also called a hash code, into an array of buckets or slots, from "
             "which the desired value can be found.")
TTFT_P, TTFT_FULL = (128, 512, 1024, 4096), (16384, 32768)
DEPTHS = (4096,)
DEPTHS_FULL = (4096, 16384, 32768, 65536)
DEPTH_NAME = {4096: "4k", 16384: "16k", 32768: "32k", 65536: "64k"}
COOL_C, COOL_MAX_S = 50.0, 600
COOL_WINDOW_S = 5  # the GPU's temperature is the highest over this many seconds: macmon leaves it out of some reads
NO_TEMP_S = 30     # no GPU temperature from macmon for this long: measure without waiting for one
SMC_MIN_S = 3.0  # sys_power and dc_in_power come from the SMC, which lags the load: shorter windows don't count them
IDLE_MAX_W = 2.0  # a Mac at rest draws well under 1 W; above this before an energy run, something else is working
MODEL_IDS = {"whittle": "whittle-ternary-9b", "baseline": "qwen35-9b"}
# A GGUF's model, from its general.name: the model column of its rows (as whittle-engine tools/bench_csv.py).
# Anything else needs --baseline-model-id.
GGUF_MODEL_IDS = ((r"^whittle\b", "whittle-ternary-9b"), (r"^qwen3\.?5-9b$", "qwen35-9b"),
                  (r"^ternary-bonsai-2-9b$", "bonsai2-ternary-9b"))
# general.file_type: llama_ftype (this fork adds WTG2_0 = 96, once called WTG), and PrismML's fork's own numbers
GGUF_FTYPE = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
              12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
              19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
              26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
              37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3", 96: "WTG2_0",
              141: "PQ2_0", 143: "PTQ1_0"}


def gguf_meta(path):
    """A GGUF's general.name and general.file_type, read from its header ({} if it isn't a GGUF)."""
    want, out = ("general.name", "general.file_type"), {}
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return {}
        u32 = lambda: struct.unpack("<I", f.read(4))[0]  # noqa: E731
        u64 = lambda: struct.unpack("<Q", f.read(8))[0]  # noqa: E731
        u32(), u64()
        for _ in range(u64()):
            key = f.read(u64()).decode("utf-8", "replace")
            t = u32()
            if t == 8:
                v = f.read(u64()).decode("utf-8", "replace")
            elif t == 9:  # an array: skipped
                et, n = u32(), u64()
                for _ in range(n) if et == 8 else ():
                    f.seek(u64(), 1)
                if et != 8:
                    f.seek(size[et] * n, 1)
                v = None
            else:
                v = struct.unpack(fmt[t], f.read(size[t]))[0]
            if key in want:
                out[key.split(".")[1]] = v
                if len(out) == len(want):
                    break
    if "file_type" in out:
        out["quant"] = GGUF_FTYPE.get(out["file_type"], f"file type {out['file_type']}")
    return out


def gguf_decode_bytes(path):
    """Bytes of weights a decode step reads from a GGUF: every tensor but the embedding table when the model has its
    own output head (a token reads one row of it) and the MTP layers (general's nextn_predict_layers, the last
    blocks; plain decode doesn't run them). The KV cache and recurrent state come on top."""
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    kv, tensors = {}, []
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return None
        u32 = lambda: struct.unpack("<I", f.read(4))[0]  # noqa: E731
        u64 = lambda: struct.unpack("<Q", f.read(8))[0]  # noqa: E731
        u32()
        n_t, n_kv = u64(), u64()
        for _ in range(n_kv):
            key = f.read(u64()).decode("utf-8", "replace")
            t = u32()
            if t == 8:
                v = f.read(u64()).decode("utf-8", "replace")
            elif t == 9:
                et, n = u32(), u64()
                for _ in range(n) if et == 8 else ():
                    f.seek(u64(), 1)
                if et != 8:
                    f.seek(size[et] * n, 1)
                v = None
            else:
                v = struct.unpack(fmt[t], f.read(size[t]))[0]
            kv[key] = v
        for _ in range(n_t):
            name = f.read(u64()).decode("utf-8", "replace")
            nd = u32()
            f.seek(8 * nd + 4, 1)  # dims, type
            tensors.append((u64(), name))
        align = kv.get("general.alignment", 32)
        start = (f.tell() + align - 1) // align * align
    end = Path(path).stat().st_size - start
    tensors.sort()
    arch = kv.get("general.architecture", "")
    blocks, nextn = kv.get(f"{arch}.block_count", 0), kv.get(f"{arch}.nextn_predict_layers", 0) or 0
    names = {n for _, n in tensors}
    total = 0
    for i, (off, name) in enumerate(tensors):
        nbytes = (tensors[i + 1][0] if i + 1 < len(tensors) else end) - off
        if name.startswith("token_embd.") and "output.weight" in names:
            continue
        if name.startswith("blk.") and int(name.split(".")[1]) >= blocks - nextn:
            continue
        total += nbytes
    return total


def gguf_model_id(name):
    for pat, mid in GGUF_MODEL_IDS:
        if re.search(pat, (name or "").strip(), re.I):
            return mid
    return None
COLS = {
    "throughput": "device,phase,setting,model,decoding,sampler,engine,basis,value,source,at,by",
    "ttft": "device,prompt,model,setting,engine,value,source,at,by",
    "energy": "device,setting,model,decoding,sampler,engine,basis,value,source,at,by",
    "memory": "device,context,model,part,engine,value,source,at,by",
    "device": "device,kind,chip,model_id,cpu_cores,gpu,gpu_cores,metal,mem_gb,gpu_budget_gb,os,os_build,"
              "power,low_power,engine,model_file,model_sha256,model_gb,parity,date,by",
}


def log(m):
    print(m, file=sys.stderr, flush=True)


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def top_processes(n=5):
    """The processes using the most CPU now, as "name 12.3%": what to close when the Mac is busy."""
    top = []
    for line in sh("ps", "-Aco", "pcpu=,comm=", "-r").splitlines():
        f = line.split(None, 1)
        if len(f) == 2 and f[1].strip() not in ("ps", "macmon"):
            top.append(f"{f[1].strip()} {f[0]}%")
        if len(top) == n:
            break
    return top


# ------------------------------------------------------------------ the machine


def energy_mode():
    """System Settings > Battery's energy mode: "Automatic", "Low Power Mode" or "High Power Mode". A Mac that offers
    High Power Mode has pmset's three-way powermode (0, 1, 2); the others have lowpowermode alone. "" if neither."""
    keys = {}
    for line in sh("pmset", "-g").splitlines():
        f = line.split()
        if len(f) == 2 and f[0] in ("powermode", "lowpowermode"):
            keys[f[0]] = f[1]
    if "powermode" in keys:
        return {"0": "Automatic", "1": "Low Power Mode", "2": "High Power Mode"}.get(keys["powermode"], "")
    if "lowpowermode" in keys:
        return "Low Power Mode" if keys["lowpowermode"] == "1" else "Automatic"
    return ""


def power_source():
    """pmset's power source, battery line and energy mode, e.g. "AC Power; 100%; charged; Automatic"."""
    out = sh("pmset", "-g", "batt").splitlines()
    src = out[0].split("'")[1] if out and "'" in out[0] else "?"
    batt = out[1].split("\t")[-1].split(" present")[0] if len(out) > 1 else "?"
    mode = energy_mode()
    return f"{src}; {batt}" + (f"; {mode}" if mode else "")


def gpu_budget():
    """Bytes the GPU may keep resident (Metal's recommendedMaxWorkingSetSize); without swift, macOS's default
    (about two thirds of RAM up to 36 GB, three quarters above)."""
    try:
        p = subprocess.run(["swift", "-e", "import Metal; print(MTLCreateSystemDefaultDevice()!.recommendedMaxWorkingSetSize)"],
                           capture_output=True, text=True, timeout=120)
        if p.returncode == 0 and p.stdout.strip().isdigit():
            return int(p.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    mem = int(sh("sysctl", "-n", "hw.memsize"))
    return int(mem * (0.75 if mem > 36 * 2**30 else 0.67))


def cpu_cores(s):
    if not s or not s.startswith("proc "):
        return s
    n = s[5:].split(":")
    return f"{n[0]} ({n[1]}P + {n[2]}E)" if len(n) >= 3 else n[0]


def machine():
    d = json.loads(sh("system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json") or "{}")
    hw = (d.get("SPHardwareDataType") or [{}])[0]
    gpu = (d.get("SPDisplaysDataType") or [{}])[0]
    chip = hw.get("chip_type") or sh("sysctl", "-n", "machdep.cpu.brand_string")
    return {"device": f"{chip.replace('Apple ', '')} {hw.get('machine_name', 'Mac')}", "chip": chip,
            "model_id": hw.get("machine_model"), "cpu_cores": cpu_cores(hw.get("number_processors")),
            "gpu_cores": gpu.get("sppci_cores"),
            "metal": (gpu.get("spdisplays_mtlgpufamilysupport") or "").replace("spdisplays_metal", "Metal "),
            "mem_gb": int(sh("sysctl", "-n", "hw.memsize")) / 2**30, "gpu_budget_gb": gpu_budget() / 2**30,
            "os": platform.mac_ver()[0], "os_build": sh("sw_vers", "-buildVersion"), "power": power_source(),
            "low_power": low_power(), "macmon": macmon_version()}


def low_power():
    """Low Power Mode on (lowpowermode 1, or powermode 1 on a Mac with the three-way setting): True or False, or ""
    when pmset says neither."""
    mode = energy_mode()
    return mode == "Low Power Mode" if mode else ""


def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(bufsize):
            h.update(b)
    return h.hexdigest()


def fork_rev():
    rev = sh("git", "-C", str(REPO), "rev-parse", "--short", "HEAD") or "unknown"
    return rev + ("+dirty" if sh("git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no") else "")


# ------------------------------------------------------------------ power and heat (macmon)


def macmon_version():
    """macmon's version ("0.8.2"), or "" without it: what its power fields mean moved between versions."""
    try:
        out = subprocess.run(["macmon", "--version"], capture_output=True, text=True).stdout.split()
    except OSError:
        return ""
    return out[-1] if out else ""


class Power:
    """macmon pipe sampler (W): CPU + GPU + ANE, summed from macmon's parts (macmon 0.12's all_power adds DRAM and the
    rest of the SoC, 0.8's does not), the GPU's temperature and clock, DRAM (ram_power + gpu_ram_power), and on macmon
    0.12 dcs_power (the memory controller and fabric), sys_power (the whole Mac) and dc_in_power (the power supply's
    input); None for those three on 0.8."""

    def __init__(self):
        self.p = subprocess.Popen(["macmon", "pipe", "-i", "200"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.samples = []
        self.no_temp = False  # set once macmon has given no GPU temperature for NO_TEMP_S
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                d = json.loads(line)
                chip = d["cpu_power"] + d["gpu_power"] + d.get("ane_power", 0.0)
                self.samples.append((time.time(), chip, d["temp"]["gpu_temp_avg"], d["gpu_freq_mhz"],
                                     d.get("ram_power", 0.0) + d.get("gpu_ram_power", 0.0),
                                     d.get("dcs_power"), d.get("sys_power"), d.get("dc_in_power"),
                                     d["cpu_power"] + d["gpu_power"], d.get("battery_charging"), d.get("battery_plugged")))
            except (ValueError, KeyError):
                pass

    def window(self, t0, t1):
        return [x for x in self.samples if t0 <= x[0] <= t1]

    @staticmethod
    def gpu_temp(samples):
        """The highest GPU temperature among the samples that have one, or None: macmon leaves
        gpu_temp_avg null on some reads (most of them on an M4 under macOS 15)."""
        return max((x[2] for x in samples if x[2] is not None), default=None)

    def cool(self):
        """Wait for the GPU to cool below COOL_C, judged over the last COOL_WINDOW_S seconds. If macmon
        gives no GPU temperature for NO_TEMP_S, say so once and stop waiting for the rest of the run."""
        t0 = time.time()
        while not self.no_temp and time.time() - t0 < COOL_MAX_S:
            now = time.time()
            t = self.gpu_temp(self.window(now - COOL_WINDOW_S, now))
            if t is not None and t < COOL_C:
                return
            if now - t0 >= NO_TEMP_S and self.gpu_temp(self.window(t0, now)) is None:
                self.no_temp = True
                log(f"macmon gave no GPU temperature for {NO_TEMP_S} s: measuring without the cool-down")
                return
            time.sleep(2)

    def idle(self, seconds=15):
        t = time.time()
        time.sleep(seconds)
        w = sorted(x[1] for x in self.window(t, time.time()))
        return statistics.median(w) if w else float("nan")

    def close(self):
        self.p.terminate()


# ------------------------------------------------------------------ parity


def logits_tool(*args, model, ngl=99):
    p = subprocess.run([str(BIN / "llama-whittle-logits"), "-m", str(model), "-ngl", str(ngl), *args],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"llama-whittle-logits failed:\n{p.stderr[-2000:]}")
    return p.stdout.strip()


def parity(model, out, n_vocab=None, step=False):
    """Every position's logits over the fixed text: as one batch (the prefill kernels), or with step a token at a
    time (--step: the decode kernels and single-token attention)."""
    ids = logits_tool("-p", DUMP_TEXT, "--tokenize", model=model, ngl=0)
    dump = out / "parity_logits.f32"
    logits_tool("--ids", ids, "--dump", str(dump), *(["--step"] if step else []), model=model)
    raw = dump.read_bytes()
    n = len(ids.split(","))
    nv = len(raw) // 4 // n
    argmax = []
    for i in range(n):
        row = struct.unpack_from(f"<{nv}f", raw, i * nv * 4)
        argmax.append(max(range(nv), key=row.__getitem__))
    res = {"ids": ids, "positions": n, "n_vocab": nv, "sha256": hashlib.sha256(raw).hexdigest(), "argmax": argmax}
    dump.unlink()  # 80 MB; the sha and the argmax are what the check needs
    return res


def parity_verdict(p, ref, ps=None):
    """p: the one-batch run (prefill kernels); ps: the token-at-a-time run (decode kernels), gated as well."""
    if not ref:
        return {"result": "no reference for this model file: nothing to compare with"}
    r = ref["parity"]
    v = {"ref_device": ref["machine"]["device"], "ref_fork": ref["fork"]}
    if p["ids"] != r["ids"]:
        return {**v, "result": "FAIL (the text tokenized differently from the reference)"}
    agree = sum(a == b for a, b in zip(p["argmax"], r["argmax"]))
    v["logits"] = "bit-identical" if p["sha256"] == r["sha256"] else "differ"
    v["argmax_agreement"] = f"{agree}/{p['positions']}"
    eng = ref.get("engine_argmax")
    if eng and len(eng) == p["positions"]:
        v["argmax_vs_engine"] = f"{sum(a == b for a, b in zip(p['argmax'], eng))}/{p['positions']}"
    if v["logits"] == "bit-identical":
        v["result"] = f"PASS (bit-identical to the {v['ref_device']})"
    elif agree >= p["positions"] - 2:
        # another GPU family can run some of llama.cpp's kernels (attention, norms) its own way
        v["result"] = f"PASS (argmax {agree}/{p['positions']} against the {v['ref_device']}, logits not bit-identical)"
    else:
        v["result"] = f"FAIL (argmax {agree}/{p['positions']} against the {v['ref_device']})"
    if ps:  # the decode kernels: against the reference's own step run, else the engine's (its dump is token by token)
        n = ps["positions"]
        rs = ref.get("parity_step")
        want, whom = ((rs["argmax"], f"the {v['ref_device']}") if rs and rs.get("ids") == ps["ids"] else
                      (eng, "the Whittle engine") if eng and len(eng) == n else (None, None))
        v["step_logits"] = ("bit-identical" if rs and ps["sha256"] == rs.get("sha256") else "differ") if rs else None
        v["step_vs_batch"] = f"{sum(a == b for a, b in zip(ps['argmax'], p['argmax']))}/{n}"
        if want:
            sa = sum(a == b for a, b in zip(ps["argmax"], want))
            v["step_argmax"] = f"{sa}/{n} against {whom}"
            ok = v["step_logits"] == "bit-identical" or sa >= n - 2
            v["result"] += (f"; decode (a token at a time): argmax {sa}/{n} against {whom}" if ok else
                            f"; FAIL decode (a token at a time): argmax {sa}/{n} against {whom}")
            if not ok and v["result"].startswith("PASS"):
                v["result"] = "FAIL: " + v["result"]
        else:
            v["result"] += "; decode (a token at a time): no reference to compare with"
    return v


# ------------------------------------------------------------------ llama-bench


def llama_bench(model, *args, timed=None):
    """llama-bench's JSON for one configuration; timed=Power to keep (start, end) for the energy window.
    Under /usr/bin/time -l, for the process's peak memory footprint."""
    cmd = ["/usr/bin/time", "-l", str(BIN / "llama-bench"), "-m", str(model), "-ngl", "99", "-fa", "1", "-o", "json", *args]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    t1 = time.time()
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{p.stderr[-2000:]}")
    r = json.loads(p.stdout)[0]
    peak = next((int(line.split()[0]) for line in p.stderr.splitlines() if "peak memory footprint" in line), None)
    return {"tps": r["avg_ts"], "stddev": r.get("stddev_ts"), "reps": len(r.get("samples_ns") or []),
            "build": r.get("build_commit"), "gpu": r.get("gpu_info"), "peak_bytes": peak, "t0": t0, "t1": t1}


def bench(model, power, full, smoke, b):
    """Fill b with the model's measurements as each lands, so a run stopped part way keeps them."""

    def run(label, *args):
        if power:
            power.cool()
        x = llama_bench(model, *args)
        if power:
            w = power.window(x["t0"], x["t1"])
            x["gpu_temp_max"] = power.gpu_temp(w)
        log(f"  {label}: {x['tps']:.1f} tok/s" + (f", peak footprint beyond the model file {x['peak_bytes'] / 1e9:.2f} GB" if x["peak_bytes"] else ""))
        return x

    def kept(label, *args):
        """run(), or None with the failure recorded, so one failed measurement doesn't stop the rest."""
        try:
            return run(label, *args)
        except RuntimeError as e:
            msg = str(e)
            why = "GPU out of memory" if "OutOfMemory" in msg or "out of memory" in msg.lower() else \
                (msg.strip().splitlines() or ["failed"])[-1][-300:]
            b.setdefault("failed", {})[label] = why
            log(f"  {label}: {why}; going on")
            return None

    def check_idle(what):
        """The chip's idle draw before a set of measurements; above IDLE_MAX_W, something else is running."""
        power.cool()
        w = power.idle()
        busy = w > IDLE_MAX_W
        if busy:
            top = top_processes()
            log(f"  {what}: idle {w:.2f} W, above {IDLE_MAX_W:.0f} W: something else is running; measuring anyway, "
                f"flagged BUSY. The most CPU now: {', '.join(top)}")
            return w, busy, top
        return w, busy, []

    reps = ["-r", "1"] if smoke else ["-r", "3"]
    if power and not smoke:  # the speed numbers need an idle Mac too, not only the energy
        b["idle_w"], b["busy"], b["busy_top"] = check_idle("speed")
    b["tg128"] = run("tg128", "-p", "0", "-n", "128", *reps)
    b["pp512"] = run("pp512", "-p", "512", "-n", "0", *reps)
    if smoke:
        return b
    b["ttft"] = {}
    for P in TTFT_P + (TTFT_FULL if full else ()):
        x = kept(f"ttft {P}", "-p", str(P), "-n", "0", "-r", "1" if P > 1024 else "3")
        if x:
            b["ttft"][P] = {**x, "s": P / x["tps"]}
    b["depth"] = {}
    for d in DEPTHS_FULL if full else DEPTHS:
        x = kept(f"decode at {d}", "-p", "0", "-n", "128", "-d", str(d), "-r", "1")
        if x:
            b["depth"][d] = x
    if power:
        idle, _, top = check_idle("energy")
        x = llama_bench(model, "-p", "0", "-n", "1024", "-r", "1")
        # the decode is the last 1024/tps seconds of the run; the rest is load and llama-bench's warm-up
        w = [s for s in power.window(x["t1"] - 1024 / x["tps"], x["t1"])]
        if w:
            watts = statistics.mean(s[1] for s in w)
            ram = statistics.mean(s[4] for s in w)
            def mean_of(i):  # a macmon 0.12 field, or None
                v = [s[i] for s in w if len(s) > i and isinstance(s[i], (int, float))]
                return statistics.mean(v) if v else None
            dcs, sysw, dc_in = mean_of(5), mean_of(6), mean_of(7)
            wider = {"j_per_tok_cpu_gpu": statistics.mean(s[8] for s in w) / x["tps"],
                     "j_per_tok_with_dram": (watts + ram) / x["tps"]}
            if dcs is not None:
                wider["j_per_tok_with_dram_dcs"] = (watts + ram + dcs) / x["tps"]
            # the Mac's system power and the power supply's input: supporting data, only with the battery not
            # charging (charging shows in both) and the charger plugged in throughout, over a window long enough
            # for the SMC's lag (macmon 0.12.1 reads sys_power a sample after dc_in_power)
            charging = any(s[9] for s in w if s[9] is not None)
            unplugged = any(s[10] is False for s in w)
            short = w[-1][0] - w[0][0] < SMC_MIN_S
            why = ("the battery was charging" if charging else f"a window under {SMC_MIN_S:.0f} s" if short else None)
            if sysw is not None and not why:
                wider["j_per_tok_system"] = sysw / x["tps"]
            if dc_in is not None and not (why or unplugged):
                wider["j_per_tok_dc_in"] = dc_in / x["tps"]
            if why or unplugged:
                wider["wider_not_valid"] = why or "the charger was unplugged"
            b["energy"] = {"tps": x["tps"], "all_w": watts, "idle_w": idle, "j_per_tok": watts / x["tps"], "ram_w": ram,
                           "dcs_w": dcs, "sys_w": sysw, "dc_in_w": dc_in, **wider,
                           "gpu_mhz": statistics.mean(s[3] for s in w), "busy": idle > IDLE_MAX_W, "busy_top": top}
            log(f"  energy: {x['tps']:.1f} tok/s at {watts:.2f} W (idle {idle:.2f} W): "
                f"{b['energy']['j_per_tok']:.3f} J/token")
    return b


# ------------------------------------------------------------------ CSV rows


def csv_rows(res, by):
    m, at = res["machine"], res["date"]
    dev = m["device"]
    where = f"on the {dev} ({m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB, macOS {m['os']}), {m['power']}"
    rows = {k: [] for k in COLS}
    clean = (not res["smoke"] and m["power"].startswith("AC Power") and res.get("power_after", "").startswith("AC Power")
             and m.get("low_power") is not True)
    for role, a in res["models"].items():
        model_id = a.get("model_id") or MODEL_IDS[role]  # older results: the role's
        rows["device"].append({"device": dev, "kind": "mac", "chip": m["chip"], "model_id": m["model_id"],
                               "cpu_cores": m["cpu_cores"], "gpu": m["chip"] + " GPU", "gpu_cores": m["gpu_cores"],
                               "metal": m["metal"], "mem_gb": m["mem_gb"], "gpu_budget_gb": m["gpu_budget_gb"], "os": m["os"],
                               "os_build": m["os_build"], "power": m["power"], "low_power": m["low_power"],
                               "engine": f"whittle-llama.cpp {res['fork']}", "model_file": a["file"], "model_sha256": a["sha256"],
                               "model_gb": a["bytes"] / 1e9, "parity": (a.get("parity_verdict") or {}).get("result", ""),
                               "date": at, "by": by})
        b = a.get("bench")
        if not clean or not b:
            continue
        # the results table keeps other runtimes of Whittle apart by the setting ("..., MLX"); this fork's Whittle rows say
        # llama.cpp. The baseline's rows are plain: llama.cpp is how its numbers are always measured.
        # this fork's Whittle rows say llama.cpp; a baseline's say its quant, unless it is the 16-bit model, whose numbers are
        # plain (llama.cpp is how they are always measured). Older results without a recorded quant were BF16 baselines.
        quant = a.get("quant") or ("WTG2_0" if role == "whittle" else "BF16")
        suf = ", llama.cpp" if role == "whittle" else ("" if quant == "BF16" else f", {quant}")
        kind = f"{quant} GGUF"
        engine = f"whittle-llama.cpp {res['fork']}, {kind}, Metal (llama-bench -fa 1), f16 KV cache"
        par = (a.get("parity_verdict") or {}).get("result")
        src0 = f"scripts/whittle-bench.py (whittle-llama.cpp {res['fork']}) {where}" + (f"; parity {par}" if par else "")
        base = {"device": dev, "model": model_id, "at": at, "by": by}
        # a busy Mac before the speed measurements: they are out; the energy run (its own idle check) may stay
        busy = b.get("busy")
        t = rows["throughput"] if not busy else []

        def reps(x):
            return f"mean of {x['reps']}" if x["reps"] > 1 else "one run"

        if "tg128" in b:
            x = b["tg128"]
            t.append({**base, "phase": "decode", "setting": "tg128" + suf, "decoding": "plain", "sampler": "", "engine": engine,
                      "basis": "", "value": x["tps"], "source": f"{src0}: llama-bench -p 0 -n 128, {reps(x)}"})
        if "pp512" in b:
            x = b["pp512"]
            t.append({**base, "phase": "prefill", "setting": "pp512" + suf, "decoding": "", "sampler": "", "engine": engine,
                      "basis": "", "value": x["tps"], "source": f"{src0}: llama-bench -p 512 -n 0, {reps(x)}"})
        for d, x in (b.get("depth") or {}).items():
            t.append({**base, "phase": "decode", "setting": DEPTH_NAME[int(d)] + suf, "decoding": "plain", "sampler": "",
                      "engine": engine, "basis": "", "value": x["tps"],
                      "source": f"{src0}: llama-bench -p 0 -n 128 -d {d}, {reps(x)}"})
        for P, x in (b.get("ttft") or {}).items() if not busy else ():
            rows["ttft"].append({**base, "prompt": P, "setting": suf[2:], "engine": engine,
                                 "value": x["s"] * 1000,
                                 "source": f"{src0}: llama-bench -p {P} -n 0 (a {int(P):,}-token prompt through to the first "
                                           f"token's logits), {reps(x)}"})
        en = b.get("energy")
        if en and not en["busy"]:
            rows["energy"].append({**base, "setting": "New chat, 1,024-token decode" + suf, "decoding": "plain", "sampler": "",
                                   "engine": engine, "basis": "", "value": en["j_per_tok"],
                                   "source": f"{src0}: llama-bench -p 0 -n 1024, macmon CPU + GPU + ANE {en['all_w']:.2f} W (DRAM, "
                                             f"which macmon reports apart, not included"
                                             + (f": {en['ram_w']:.2f} W more" if en.get("ram_w") is not None else "")
                                             + f"; not wall power; no idle subtracted, idle {en['idle_w']:.2f} W) "
                                             f"over {en['tps']:.1f} tok/s, GPU {en['gpu_mhz']:.0f} MHz"})
            for sfx, key, what in ((", CPU and GPU only", "j_per_tok_cpu_gpu", "cpu_power + gpu_power (what "
                                    "powermetrics-based figures measure)"),
                                   (", with DRAM", "j_per_tok_with_dram", "CPU + GPU + ANE + DRAM (ram_power + gpu_ram_power)"),
                                   (", with DRAM and DCS", "j_per_tok_with_dram_dcs",
                                    "CPU + GPU + ANE + DRAM + DCS (the memory controller and fabric; macmon 0.12)"),
                                   (", system power", "j_per_tok_system", "sys_power, the whole Mac (macmon 0.12), battery "
                                    "not charging; supporting data, not a headline basis"),
                                   (", power supply input", "j_per_tok_dc_in", "dc_in_power, the DC power the Mac draws "
                                    "from its power supply (macmon 0.12), battery not charging, the charger straight into "
                                    "the Mac; supporting data, not a headline basis")):
                if en.get(key, en.get(key.replace("_dc_in", "_wall"))) is not None:  # "_wall": its name in older results
                    rows["energy"].append({**base, "setting": "New chat, 1,024-token decode" + suf + sfx, "decoding": "plain",
                                           "sampler": "", "engine": engine, "basis": "",
                                           "value": en.get(key, en.get(key.replace("_dc_in", "_wall"))),
                                           "source": f"{src0}: llama-bench -p 0 -n 1024, macmon {what}; not wall power; no "
                                                     f"idle subtracted, over {en['tps']:.1f} tok/s"})
        mem = [("New chat", b["tg128"], "llama-bench -p 0 -n 128")] if "tg128" in b and not busy else []
        if (b.get("depth") or {}).get(4096) and not busy:
            mem.append(("4k", b["depth"][4096], "llama-bench -p 0 -n 128 -d 4096"))
        for ctx, x, how in mem:
            rows["memory"].append({"device": dev, "context": ctx + suf, "model": model_id, "part": "file", "engine": engine,
                                   "value": a["bytes"] / 1e9, "at": at, "by": by,
                                   "source": f"{a['file']}, {a['bytes']:,} bytes, mapped and read in place by the GPU, {where}"})
            if x.get("peak_bytes"):
                rows["memory"].append({"device": dev, "context": ctx + suf, "model": model_id, "part": "process",
                                       "engine": engine, "value": x["peak_bytes"] / 1e9, "at": at, "by": by,
                                       "source": f"{how}, /usr/bin/time -l peak memory footprint {x['peak_bytes']:,} bytes, "
                                                 f"{where}"})
    return rows, clean


def write_csv(rows, out):
    d = out / "csv"
    d.mkdir(exist_ok=True)
    for name, rs in rows.items():
        p = d / f"{name}.csv"
        if not rs:
            p.unlink(missing_ok=True)
            continue
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, COLS[name].split(","))
            w.writeheader()
            w.writerows(rs)
    return d


# ------------------------------------------------------------------ summary


def summary(res):
    m = res["machine"]
    L = [f"# Whittle on whittle-llama.cpp, {m['device']}", "",
         f"{m['chip']}, {m['cpu_cores']} CPU cores, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB (GPU may use "
         f"{m['gpu_budget_gb']:.1f} GB), macOS {m['os']} ({m['os_build']}); {m['power']}. whittle-llama.cpp {res['fork']}, "
         f"{res['date']}." + (" Smoke check: the numbers are only a check." if res["smoke"] else ""), ""]
    for role, a in res["models"].items():
        what = f"{a['name']}, {a['quant']}, " if a.get("name") and a.get("quant") else ""
        L.append(f"## {a['file']} ({what}{a['bytes'] / 1e9:.2f} GB, sha256 {a['sha256'][:12]})")
        L.append("")
        v = a.get("parity_verdict")
        if v:
            extra = f"; argmax against the Whittle engine {v['argmax_vs_engine']}" if v.get("argmax_vs_engine") else ""
            L += [f"**Parity: {v['result']}**{extra}.", ""]
        if a.get("skipped"):
            L += [f"Not run: {a['skipped']}.", ""]
        b = a.get("bench")
        if b:
            L += ["| Measure | Value |", "|---|---|"]
            if b.get("busy"):
                L[-2] = "| Measure (BUSY: re-run with the Mac idle) | Value |"
            if "tg128" in b:
                L.append(f"| tg128 | {b['tg128']['tps']:.1f} tok/s |")
                if a.get("decode_bytes"):  # how close decode is to the memory's limit (whittle-engine's tg_cli --time bw measures it)
                    gb = a["decode_bytes"] / 1e9
                    L.append(f"| weights a decode step reads; tg128's bandwidth | {gb:.2f} GB; {gb * b['tg128']['tps']:.0f} GB/s |")
            if "pp512" in b:
                L.append(f"| pp512 | {b['pp512']['tps']:.0f} tok/s |")
            for P, x in (b.get("ttft") or {}).items():
                L.append(f"| time to first token, {int(P):,} tokens | {x['s'] * 1000:.0f} ms |")
            for d, x in (b.get("depth") or {}).items():
                L.append(f"| decode at {DEPTH_NAME[int(d)]} | {x['tps']:.1f} tok/s |")
            for name, x in (("new chat", b.get("tg128") or {}), ("4k", (b.get("depth") or {}).get("4096") or (b.get("depth") or {}).get(4096) or {})):
                if x.get("peak_bytes"):
                    L.append(f"| memory beyond the model file, {name} (peak footprint) | {x['peak_bytes'] / 1e9:.2f} GB |")
            en = b.get("energy")
            if en:
                L.append(f"| energy, 1,024-token decode | {en['j_per_tok']:.3f} J/token ({en['all_w']:.1f} W"
                         + (", BUSY: re-run with the Mac idle" if en["busy"] else "") + ") |")
            L.append("")
            if b.get("failed"):
                L += ["Not measured: " + "; ".join(f"{k} ({v})" for k, v in b["failed"].items()) + ".", ""]
            if b.get("busy"):
                top = ", ".join(b.get("busy_top") or [])
                L += [f"The Mac drew {b['idle_w']:.1f} W at idle (above {IDLE_MAX_W:.0f} W), so the speed numbers are kept out "
                      f"of the CSVs" + (f"; using the most CPU then: {top}" if top else "") + ".", ""]
        if a.get("stopped"):
            L += [f"Stopped before the end: {a['stopped'].strip().splitlines()[-1] if a['stopped'].strip() else ''}", ""]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ main


def main():
    global BIN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_MODEL),
                    help="the Whittle GGUF (default: %(default)s, from $WHITTLE_MODELS or ~/models/whittle)")
    ap.add_argument("--baseline", help="also measure this GGUF the same way, e.g. Qwen3.5-9B-BF16.gguf, the model Whittle "
                                       "was made from (it needs a Mac whose GPU may use about 19 GB)")
    ap.add_argument("--baseline-model-id", help="the baseline's model column in the CSVs (default: from its general.name, "
                                                "qwen35-9b for Qwen3.5-9B, bonsai2-ternary-9b for Ternary-Bonsai-2-9B)")
    ap.add_argument("--bin-dir", default=str(REPO / "build" / "bin"), help="where llama-bench and llama-whittle-logits are")
    ap.add_argument("--smoke", action="store_true", help="parity, tg128 and pp512 once (minutes; battery is fine)")
    ap.add_argument("--full", action="store_true", help="time to first token at 16k and 32k, decode at 16k, 32k and 64k too")
    ap.add_argument("--only", default="parity,bench", help="comma list of parity,bench")
    ap.add_argument("--allow-battery", action="store_true", help="bench on battery (no CSV rows)")
    ap.add_argument("--no-energy", action="store_true", help="measure without macmon: no energy and no cool-down")
    ap.add_argument("--allow-low-power", action="store_true", help="bench in Low Power Mode (no CSV rows)")
    ap.add_argument("--make-ref", action="store_true", help="write this Mac's parity as the reference for --model")
    ap.add_argument("--engine-ref", help="with --make-ref: the Whittle engine's refs/<sha>.json for the same model, so the "
                                         "check reports the distance to the engine")
    ap.add_argument("--by", default=sh("git", "config", "user.name") or sh("id", "-F") or getpass.getuser(),
                    help="who ran it, for the CSVs' by column (default: git config user.name, else the Mac account's full name)")
    ap.add_argument("--out", help="result directory (default whittle_bench_<Mac>_<date>_<energy mode>)")
    a = ap.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("needs an Apple-silicon Mac")
    BIN = Path(a.bin_dir)
    for b in ("llama-bench", "llama-whittle-logits"):
        if not (BIN / b).exists():
            sys.exit(f"{BIN / b} not found. Build it once:\n  cmake -B build && cmake --build build --config Release -j "
                     "--target llama-bench llama-whittle-logits")
    only = set(a.only.split(","))
    if "bench" in only and not a.smoke and not power_source().startswith("AC Power") and not a.allow_battery:
        sys.exit(f"on battery ({power_source()}): plug in (or --smoke, or --allow-battery)")
    if "bench" in only and not a.smoke and low_power() is True and not a.allow_low_power:
        sys.exit("Low Power Mode is on (pmset -g: lowpowermode 1), which caps the GPU's clock: turn it off in "
                 "System Settings > Battery > Low Power Mode (Never), or sudo pmset -a lowpowermode 0, "
                 "then run this again (or --allow-low-power)")
    if "bench" in only and not shutil.which("macmon"):
        if not (a.smoke or a.no_energy):  # energy is part of every measuring run, as in whittle-engine's benches
            sys.exit("macmon not found: brew install macmon (it reads the chip's energy; --no-energy measures without it)")
        log("macmon not found (brew install macmon): no energy, and no cool-down between measurements")

    m = machine()
    slug = {"High Power Mode": "_high-power", "Low Power Mode": "_low-power", "Automatic": "_automatic"}.get(energy_mode(), "")
    out = Path(a.out or f"whittle_bench_{m['device'].replace(' ', '_')}_{datetime.date.today()}{slug}" + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    log(f"{m['device']}: {m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB (GPU may use {m['gpu_budget_gb']:.1f}), "
        f"macOS {m['os']}; {m['power']}. Results go to {out}")
    res = {"machine": m, "fork": fork_rev(), "date": str(datetime.date.today()), "smoke": a.smoke, "models": {}}
    path = out / "results.json"

    def save():
        path.write_text(json.dumps(res, indent=1, default=str))

    roles = [("whittle", Path(a.model).expanduser())] + ([("baseline", Path(a.baseline).expanduser())] if a.baseline else [])
    for role, p in roles:
        if not p.exists():
            sys.exit(f"{p} not found")
        meta = gguf_meta(p)  # the file's own model and quant, so a baseline's rows say what it is
        mid = (a.baseline_model_id if role == "baseline" else None) or gguf_model_id(meta.get("name"))
        if not mid:
            sys.exit(f"{p.name} is {meta.get('name') or 'unnamed'} ({meta.get('quant', '?')}): pass --baseline-model-id, "
                     "its model column in the CSVs")
        if role == "whittle" and meta.get("quant") != "WTG2_0":
            sys.exit(f"--model {p.name} is {meta.get('name')} ({meta.get('quant')}), not a Whittle GGUF (WTG2_0): pass it as "
                     "--baseline")
        log(f"hashing {p.name} ({meta.get('name')}, {meta.get('quant')}, model {mid}) ...")
        res["models"][role] = {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p), **meta, "model_id": mid,
                               "decode_bytes": gguf_decode_bytes(p)}
    save()

    if "parity" in only:
        a_w = res["models"]["whittle"]
        log("parity: every position's logits over a fixed text ...")
        a_w["parity"] = parity(roles[0][1], out)
        log("parity: the same text a token at a time (the decode kernels) ...")
        a_w["parity_step"] = parity(roles[0][1], out, step=True)
        ref_path = REFS / f"{a_w['sha256'][:12]}.json"
        if a.make_ref:
            ref = {"machine": m, "fork": res["fork"], "date": res["date"], "model": {k: a_w[k] for k in ("file", "sha256")},
                   "parity": a_w["parity"], "parity_step": a_w["parity_step"]}
            if a.engine_ref:
                ref["engine_argmax"] = json.loads(Path(a.engine_ref).read_text())["parity"]["dump"]["argmax"]
            REFS.mkdir(exist_ok=True)
            ref_path.write_text(json.dumps(ref, indent=1))
            log(f"wrote the reference {ref_path}")
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
        a_w["parity_verdict"] = parity_verdict(a_w["parity"], ref, a_w["parity_step"])
        log(f"parity: {a_w['parity_verdict']['result']}")
        save()

    if "bench" in only:
        budget = m["gpu_budget_gb"] * 2**30
        power = Power() if shutil.which("macmon") else None
        try:
            for role, p in roles:
                x = res["models"][role]
                if x["bytes"] + 1.5 * 2**30 > budget:
                    x["skipped"] = (f"doesn't fit: needs about {(x['bytes'] + 1.5 * 2**30) / 2**30:.1f} GB, the GPU may use "
                                    f"{budget / 2**30:.1f} GB")
                    log(f"{p.name}: {x['skipped']}")
                    continue
                log(f"bench {p.name} ...")
                try:
                    bench(p, power, a.full, a.smoke, x.setdefault("bench", {}))
                except Exception as e:  # keep what was measured, and the other model
                    x["stopped"] = str(e)[-1500:]
                    log(f"bench {p.name}: stopped: {str(e)[-1500:]}")
                save()
        finally:
            if power:
                power.close()
    res["power_after"] = power_source()
    save()
    rows, clean = csv_rows(res, a.by)
    d = write_csv(rows, out)
    text = summary(res)
    (out / "summary.md").write_text(text)
    print(text)
    n = sum(len(r) for k, r in rows.items() if k != "device")
    log(f"wrote {path}, {out / 'summary.md'} and {d} ({n} CSV rows"
        + ("" if clean else "; a smoke check, on battery or in Low Power Mode, so the device only") + f"). Everything is in {out}.")


BIN = None

if __name__ == "__main__":
    main()
