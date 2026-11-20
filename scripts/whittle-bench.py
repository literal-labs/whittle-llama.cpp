#!/usr/bin/env python3
"""Whittle on this fork, on any Apple-silicon Mac: a parity check, then llama-bench's numbers, as a
summary and as CSV rows.

    cmake -B build && cmake --build build --config Release -j --target llama-bench llama-whittle-logits   # once
    python3 scripts/whittle-bench.py --model whittle-9b-WTG.gguf --smoke          # minutes, battery is fine
    python3 scripts/whittle-bench.py --model whittle-9b-WTG.gguf                  # ~20 min, on mains
    python3 scripts/whittle-bench.py --model whittle-9b-WTG.gguf --baseline Qwen3.5-9B-BF16.gguf   # + the model it came from

What it runs:

- parity: every position's logits over a fixed text (llama-whittle-logits --dump, on the GPU), against
  scripts/whittle-bench-refs/<model sha256[:12]>.json: the dump's sha256 (equal = bit-identical logits)
  and argmax agreement. The reference also holds the Whittle engine's argmax over the same text, so the
  check says how far this fork is from the engine too.
- bench (llama-bench -fa 1 -ngl 99, on mains): tg128 and pp512; time to first token at 128, 512, 1,024
  and 4,096 prompt tokens (llama-bench -p P -n 0); decode at depth 4k (--full: 16k and 32k too); the
  process's peak memory at a new chat and at 4k; and, with macmon (brew install macmon), the chip's energy
  per token over a 1,024-token decode. Each model in turn; the GPU cools below 50 C before every
  measurement when macmon is there.

Results land in whittle_bench_<Mac>_<date>/: results.json, summary.md, and csv/ (throughput, ttft, energy,
memory, one row per number, and device.csv, this Mac's spec). Send the whole folder back. The columns are
the Whittle engine's benches' (whittle-engine tools/bench_csv.py), so rows from both append to one table.
"""

import argparse
import getpass
import csv
import datetime
import hashlib
import json
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REFS = Path(__file__).resolve().parent / "whittle-bench-refs"
# the Whittle engine's parity text (whittle-engine tools/device_bench/tg_device_bench.py), so the two compare
DUMP_TEXT = ("The quick brown fox jumps over the lazy dog. In computer science, a hash table is a data "
             "structure that implements an associative array, also called a dictionary or simply map; an "
             "associative array is an abstract data type that maps keys to values. A hash table uses a hash "
             "function to compute an index, also called a hash code, into an array of buckets or slots, from "
             "which the desired value can be found.")
TTFT_P = (128, 512, 1024, 4096)
DEPTHS = (4096,)
DEPTHS_FULL = (4096, 16384, 32768)
DEPTH_NAME = {4096: "4k", 16384: "16k", 32768: "32k"}
COOL_C, COOL_MAX_S = 50.0, 600
COOL_WINDOW_S = 5  # the GPU's temperature is the highest over this many seconds: macmon leaves it out of some reads
NO_TEMP_S = 30     # no GPU temperature from macmon for this long: measure without waiting for one
IDLE_MAX_W = 2.0  # a Mac at rest draws well under 1 W; above this before an energy run, something else is working
MODEL_IDS = {"whittle": "whittle-ternary-9b", "baseline": "qwen35-9b"}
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


# ------------------------------------------------------------------ the machine


def power_source():
    out = sh("pmset", "-g", "batt").splitlines()
    src = out[0].split("'")[1] if out and "'" in out[0] else "?"
    batt = out[1].split("\t")[-1].split(" present")[0] if len(out) > 1 else "?"
    return f"{src}; {batt}"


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
            "low_power": low_power()}


def low_power():
    """pmset's lowpowermode: True, False, or "" when this Mac has no such setting."""
    for line in sh("pmset", "-g").splitlines():
        f = line.split()
        if len(f) == 2 and f[0] == "lowpowermode":
            return f[1] == "1"
    return ""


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


class Power:
    """macmon pipe sampler: all_power = CPU + GPU + ANE + DRAM (W), and the GPU's temperature."""

    def __init__(self):
        self.p = subprocess.Popen(["macmon", "pipe", "-i", "200"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.samples = []
        self.no_temp = False  # set once macmon has given no GPU temperature for NO_TEMP_S
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                d = json.loads(line)
                self.samples.append((time.time(), d["all_power"], d["temp"]["gpu_temp_avg"], d["gpu_freq_mhz"]))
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


def parity(model, out, n_vocab=None):
    ids = logits_tool("-p", DUMP_TEXT, "--tokenize", model=model, ngl=0)
    dump = out / "parity_logits.f32"
    logits_tool("--ids", ids, "--dump", str(dump), model=model)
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


def parity_verdict(p, ref):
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


def bench(model, power, full, smoke):
    b = {}

    def run(label, *args):
        if power:
            power.cool()
        x = llama_bench(model, *args)
        if power:
            w = power.window(x["t0"], x["t1"])
            x["gpu_temp_max"] = power.gpu_temp(w)
        log(f"  {label}: {x['tps']:.1f} tok/s" + (f", peak footprint beyond the model file {x['peak_bytes'] / 1e9:.2f} GB" if x["peak_bytes"] else ""))
        return x

    reps = ["-r", "1"] if smoke else ["-r", "3"]
    b["tg128"] = run("tg128", "-p", "0", "-n", "128", *reps)
    b["pp512"] = run("pp512", "-p", "512", "-n", "0", *reps)
    if smoke:
        return b
    b["ttft"] = {}
    for P in TTFT_P:
        x = run(f"ttft {P}", "-p", str(P), "-n", "0", "-r", "1" if P > 1024 else "3")
        b["ttft"][P] = {**x, "s": P / x["tps"]}
    b["depth"] = {}
    for d in DEPTHS_FULL if full else DEPTHS:
        b["depth"][d] = run(f"decode at {d}", "-p", "0", "-n", "128", "-d", str(d), "-r", "1")
    if power:
        power.cool()
        idle = power.idle()
        x = llama_bench(model, "-p", "0", "-n", "1024", "-r", "1")
        # the decode is the last 1024/tps seconds of the run; the rest is load and llama-bench's warm-up
        w = [s for s in power.window(x["t1"] - 1024 / x["tps"], x["t1"])]
        if w:
            watts = statistics.mean(s[1] for s in w)
            b["energy"] = {"tps": x["tps"], "all_w": watts, "idle_w": idle, "j_per_tok": watts / x["tps"],
                           "gpu_mhz": statistics.mean(s[3] for s in w), "busy": idle > IDLE_MAX_W}
            log(f"  energy: {x['tps']:.1f} tok/s at {watts:.2f} W (idle {idle:.2f} W): "
                f"{b['energy']['j_per_tok']:.3f} J/token")
    return b


# ------------------------------------------------------------------ CSV rows


def csv_rows(res, by):
    m, at = res["machine"], res["date"]
    dev = m["device"]
    where = f"on the {dev} ({m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB, macOS {m['os']}), {m['power']}"
    rows = {k: [] for k in COLS}
    clean = not res["smoke"] and m["power"].startswith("AC Power") and res.get("power_after", "").startswith("AC Power")
    for role, a in res["models"].items():
        model_id = MODEL_IDS[role]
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
        suf = ", llama.cpp" if role == "whittle" else ""
        kind = "WTG GGUF" if role == "whittle" else "BF16 GGUF"
        engine = f"whittle-llama.cpp {res['fork']}, {kind}, Metal (llama-bench -fa 1), f16 KV cache"
        par = (a.get("parity_verdict") or {}).get("result")
        src0 = f"scripts/whittle-bench.py (whittle-llama.cpp {res['fork']}) {where}" + (f"; parity {par}" if par else "")
        base = {"device": dev, "model": model_id, "at": at, "by": by}
        t = rows["throughput"]

        def reps(x):
            return f"mean of {x['reps']}" if x["reps"] > 1 else "one run"

        x = b["tg128"]
        t.append({**base, "phase": "decode", "setting": "tg128" + suf, "decoding": "plain", "sampler": "", "engine": engine,
                  "basis": "", "value": x["tps"], "source": f"{src0}: llama-bench -p 0 -n 128, {reps(x)}"})
        x = b["pp512"]
        t.append({**base, "phase": "prefill", "setting": "pp512" + suf, "decoding": "", "sampler": "", "engine": engine,
                  "basis": "", "value": x["tps"], "source": f"{src0}: llama-bench -p 512 -n 0, {reps(x)}"})
        for d, x in (b.get("depth") or {}).items():
            t.append({**base, "phase": "decode", "setting": DEPTH_NAME[int(d)] + suf, "decoding": "plain", "sampler": "",
                      "engine": engine, "basis": "", "value": x["tps"],
                      "source": f"{src0}: llama-bench -p 0 -n 128 -d {d}, {reps(x)}"})
        for P, x in (b.get("ttft") or {}).items():
            rows["ttft"].append({**base, "prompt": P, "setting": "llama.cpp" if role == "whittle" else "", "engine": engine,
                                 "value": x["s"] * 1000,
                                 "source": f"{src0}: llama-bench -p {P} -n 0 (a {int(P):,}-token prompt through to the first "
                                           f"token's logits), {reps(x)}"})
        en = b.get("energy")
        if en and not en["busy"]:
            rows["energy"].append({**base, "setting": "New chat, 1,024-token decode" + suf, "decoding": "plain", "sampler": "",
                                   "engine": engine, "basis": "", "value": en["j_per_tok"],
                                   "source": f"{src0}: llama-bench -p 0 -n 1024, macmon all_power {en['all_w']:.2f} W (CPU + GPU "
                                             f"+ ANE + DRAM, not wall power; no idle subtracted, idle {en['idle_w']:.2f} W) "
                                             f"over {en['tps']:.1f} tok/s, GPU {en['gpu_mhz']:.0f} MHz"})
        mem = [("New chat", b["tg128"], "llama-bench -p 0 -n 128")]
        if (b.get("depth") or {}).get(4096):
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
        L.append(f"## {a['file']} ({a['bytes'] / 1e9:.2f} GB, sha256 {a['sha256'][:12]})")
        L.append("")
        v = a.get("parity_verdict")
        if v:
            extra = f"; argmax against the Whittle engine {v['argmax_vs_engine']}" if v.get("argmax_vs_engine") else ""
            L += [f"**Parity: {v['result']}**{extra}.", ""]
        if a.get("skipped"):
            L += [f"Not run: {a['skipped']}.", ""]
        b = a.get("bench")
        if b:
            L += ["| Measure | Value |", "|---|---|", f"| tg128 | {b['tg128']['tps']:.1f} tok/s |",
                  f"| pp512 | {b['pp512']['tps']:.0f} tok/s |"]
            for P, x in (b.get("ttft") or {}).items():
                L.append(f"| time to first token, {int(P):,} tokens | {x['s'] * 1000:.0f} ms |")
            for d, x in (b.get("depth") or {}).items():
                L.append(f"| decode at {DEPTH_NAME[int(d)]} | {x['tps']:.1f} tok/s |")
            for name, x in (("new chat", b["tg128"]), ("4k", (b.get("depth") or {}).get("4096") or (b.get("depth") or {}).get(4096) or {})):
                if x.get("peak_bytes"):
                    L.append(f"| memory beyond the model file, {name} (peak footprint) | {x['peak_bytes'] / 1e9:.2f} GB |")
            en = b.get("energy")
            if en:
                L.append(f"| energy, 1,024-token decode | {en['j_per_tok']:.3f} J/token ({en['all_w']:.1f} W"
                         + (", BUSY: re-run with the Mac idle" if en["busy"] else "") + ") |")
            L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ main


def main():
    global BIN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the Whittle GGUF (convert_whittlebin_to_gguf.py's output)")
    ap.add_argument("--baseline", help="also measure this GGUF the same way, e.g. Qwen3.5-9B-BF16.gguf, the model Whittle "
                                       "was made from (it needs a Mac whose GPU may use about 19 GB)")
    ap.add_argument("--bin-dir", default=str(REPO / "build" / "bin"), help="where llama-bench and llama-whittle-logits are")
    ap.add_argument("--smoke", action="store_true", help="parity, tg128 and pp512 once (minutes; battery is fine)")
    ap.add_argument("--full", action="store_true", help="decode at 16k and 32k too")
    ap.add_argument("--only", default="parity,bench", help="comma list of parity,bench")
    ap.add_argument("--allow-battery", action="store_true", help="bench on battery (no CSV rows)")
    ap.add_argument("--make-ref", action="store_true", help="write this Mac's parity as the reference for --model")
    ap.add_argument("--engine-ref", help="with --make-ref: the Whittle engine's refs/<sha>.json for the same model, so the "
                                         "check reports the distance to the engine")
    ap.add_argument("--by", default=sh("git", "config", "user.name") or sh("id", "-F") or getpass.getuser(),
                    help="who ran it, for the CSVs' by column (default: git config user.name, else the Mac account's full name)")
    ap.add_argument("--out", help="result directory (default whittle_bench_<Mac>_<date>)")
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
    if "bench" in only and not shutil.which("macmon"):
        log("macmon not found (brew install macmon): no energy, and no cool-down between measurements")

    m = machine()
    out = Path(a.out or f"whittle_bench_{m['device'].replace(' ', '_')}_{datetime.date.today()}" + ("_smoke" if a.smoke else ""))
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
        log(f"hashing {p.name} ...")
        res["models"][role] = {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}
    save()

    if "parity" in only:
        a_w = res["models"]["whittle"]
        log("parity: every position's logits over a fixed text ...")
        a_w["parity"] = parity(roles[0][1], out)
        ref_path = REFS / f"{a_w['sha256'][:12]}.json"
        if a.make_ref:
            ref = {"machine": m, "fork": res["fork"], "date": res["date"], "model": {k: a_w[k] for k in ("file", "sha256")},
                   "parity": a_w["parity"]}
            if a.engine_ref:
                ref["engine_argmax"] = json.loads(Path(a.engine_ref).read_text())["parity"]["dump"]["argmax"]
            REFS.mkdir(exist_ok=True)
            ref_path.write_text(json.dumps(ref, indent=1))
            log(f"wrote the reference {ref_path}")
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
        a_w["parity_verdict"] = parity_verdict(a_w["parity"], ref)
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
                x["bench"] = bench(p, power, a.full, a.smoke)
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
        + ("" if clean else "; a smoke check or on battery, so the device only") + f"). Send the whole {out} folder back.")


BIN = None

if __name__ == "__main__":
    main()
