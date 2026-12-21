"""Resumable job runner. Usage: python -m clbm.runner [--groups A_repro C_ref ...] [--workers 2] [--list]

One JSON per job in data/raw/<id>.json, written atomically. A stored result is reused only if its job spec AND the
hash of the numerics (model.py, series.py) equal the current ones; otherwise it is recomputed (the stale file is
moved to data/raw_stale/). Console lines are appended to a new log file in logs/ on every invocation.
"""
import argparse
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
NSAMP = 48


def code_hash(flow=None):
    """Hash of the numerics a job depends on: model.py + series.py (+ flows_extra.py for post-freeze flows)."""
    h = hashlib.sha256()
    files = ["model.py", "series.py"]
    if flow is not None and flow.get("name") in ("lamb",):
        files.append("flows_extra.py")
    for fn in files:
        with open(os.path.join(os.path.dirname(__file__), fn), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def resolve_params(rule):
    from . import model as M
    if rule["kind"] == "paper":
        return M.params_paper(rule["Re"], rule["beta"], rule["u0"], rule["convention"])
    return M.params_free(rule["Re"], rule["Nx"], rule["u_ini"])


def payload_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _round(x, sig=5):
    if isinstance(x, list):
        return [_round(v, sig) for v in x]
    if isinstance(x, float):
        return float(f"{x:.{sig - 1}e}") if x == x else None
    return x


def stored_ok(job, chash):
    fn = os.path.join(RAW, job["id"] + ".json")
    if not os.path.exists(fn):
        return False
    try:
        with open(fn) as f:
            d = json.load(f)
    except Exception:
        return False
    same = (d.get("job") == {k: job[k] for k in ("flow", "rule", "Nmax")} and d.get("meta", {}).get("code_hash") == (chash or code_hash(job["flow"]))
            and d.get("payload_sha256") == payload_hash(d.get("payload")))
    if not same:
        os.makedirs(os.path.join(ROOT, "data", "raw_stale"), exist_ok=True)
        os.replace(fn, os.path.join(ROOT, "data", "raw_stale", f"{job['id']}_{int(time.time())}.json"))
    return same


def execute(job):
    import numpy, scipy
    from . import series as S
    t0 = time.time()
    p = resolve_params(job["rule"])
    res = S.run(job["flow"], p, Nmax=job["Nmax"], nsamp=NSAMP)
    res["sampled"] = {k: _round(v) for k, v in res["sampled"].items()}
    payload = dict(params=p, result=res)
    out = dict(id=job["id"], job={k: job[k] for k in ("flow", "rule", "Nmax")}, payload=payload,
               payload_sha256=payload_hash(payload),
               meta=dict(code_hash=code_hash(job["flow"]), elapsed_s=round(time.time() - t0, 2),
                         finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                         numpy=numpy.__version__, python=sys.version.split()[0]))
    tmp = os.path.join(RAW, job["id"] + ".tmp")
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, os.path.join(RAW, job["id"] + ".json"))
    return job["id"], out["meta"]["elapsed_s"], res["status"], p


def main():
    from . import jobs as J
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=J.ORDER)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    G = J.groups()
    chash = code_hash()
    todo, seen, total = [], set(), 0
    for gname in a.groups:
        for jb in G[gname]:
            if jb["id"] in seen:
                continue
            seen.add(jb["id"]); total += 1
            if not stored_ok(jb, None):
                p = resolve_params(jb["rule"])
                todo.append((p["Nx"] * p["Ny"] * p["T"], gname, jb))
    order = {g: i for i, g in enumerate(a.groups)}
    todo.sort(key=lambda x: (order[x[1]], x[0]))
    if a.list:
        print(f"{total} unique jobs in {a.groups}; {len(todo)} to run; work units {sum(t[0] for t in todo):.3e}")
        return
    log = os.path.join(ROOT, "logs", f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log")
    def say(msg):
        line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with open(log, "a") as f:
            f.write(line + "\n")
    say(f"START groups={a.groups} code_hash={chash} unique_jobs={total} to_run={len(todo)} workers={a.workers}")
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        for i, (jid, el, status, p) in enumerate(pool.imap_unordered(execute, [t[2] for t in todo]), 1):
            say(f"DONE {i}/{len(todo)} id={jid} status={status} Re={p['Re']:g} Nx={p['Nx']} T={p['T']} "
                f"u_ini={p['u_ini']:.6g} elapsed={el}s")
    say(f"END wall={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
