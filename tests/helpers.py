import json
import os
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpufarm import config  # noqa: E402


def make_site(tmp: Path, *, scheduler="local", name="t", **over):
    data = {
        "scheduler": scheduler,
        "root": str(tmp / "state"),
        "python": sys.executable,
        "vars": {"runs": "{root}/runs", "data": str(tmp / "data")},
        "local": {"gpus": [0, 1], "nvidia_smi": False, "term_grace": 3},
        "fleet": {"gpu_check": False, "idle_poll": 0.2, "term_grace": 3, "preempt_grace": 3,
                  "stall_minutes": 0},
        "slurm": {"allow_cpus_per_task": False, "allow_mem": False, "partition": "gpu",
                  "default_time": "12:00:00", "cpus_per_gpu": 16},
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k].update(v)
        else:
            data[k] = v
    cfgp = tmp / "config.json"
    cfgp.write_text(json.dumps({"default_site": name, "sites": {name: data}}))
    cfg = config.load(str(cfgp))
    site = cfg.site(name)
    for d in (site.root, site.logs_dir, site.jobs_dir, site.locks_dir):
        d.mkdir(parents=True, exist_ok=True)
    site.queue()
    from gpufarm import control

    control.write(site.queue_dir, dict(control.DEFAULTS), create=True)
    return site


class FakeBackend:
    """In-memory scheduler for keepalive/claim logic tests."""

    kind = "fake"

    def __init__(self):
        self.jobs = []
        self.n = 100
        self.submitted = []
        self.cancelled = []

    def list_mine(self):
        return [dict(j) for j in self.jobs]

    def submit(self, *, name, command, gpus=1, time=None, env=None, workdir=None, log=None, extra=()):
        self.n += 1
        jid = str(self.n)
        self.jobs.append({"id": jid, "name": name, "state": "PD", "gpus": gpus, "held": False,
                          "reason": "Priority", "pending_seconds": 0, "end_time": None, "node": ""})
        self.submitted.append((jid, name, command, time))
        return jid

    def cancel(self, jid):
        before = len(self.jobs)
        self.jobs = [j for j in self.jobs if j["id"] != jid]
        self.cancelled.append(jid)
        return len(self.jobs) < before

    def kill_all(self):
        self.jobs = []

    def free_gpus(self):
        return 0


FAKE_SLURM = textwrap.dedent(r'''
    #!/usr/bin/env python3
    """Minimal sbatch/squeue/scancel/sinfo stand-in backed by a JSON file."""
    import json, os, re, sys, time
    db = os.environ["FAKE_SLURM_DB"]
    def load():
        try: return json.load(open(db))
        except Exception: return {"n": 1000, "jobs": []}
    def save(d):
        tmp = db + ".tmp"; json.dump(d, open(tmp, "w")); os.replace(tmp, db)
    prog = os.path.basename(sys.argv[0]); d = load()
    if prog == "sbatch":
        script = sys.argv[-1]; text = open(script).read()
        name = re.search(r"--job-name=(\S+)", text).group(1)
        g = re.search(r"--gres=gpu:(\d+)", text); gpus = int(g.group(1)) if g else 0
        d["n"] += 1
        d["jobs"].append({"id": str(d["n"]), "name": name, "state": "PENDING", "gpus": gpus,
                          "script": script, "submit": time.strftime("%Y-%m-%dT%H:%M:%S")})
        save(d); print(d["n"])
    elif prog == "squeue":
        for j in d["jobs"]:
            print(f"{j['id']}|{j['name']}|{j['state']}|gres/gpu:{j['gpus']}|{'None' if j['state']=='RUNNING' else 'Priority'}|{j['submit']}|N/A|{'node1' if j['state']=='RUNNING' else ''}|0:00")
    elif prog == "scancel":
        d["jobs"] = [j for j in d["jobs"] if j["id"] != sys.argv[-1]]; save(d)
    elif prog == "sinfo":
        print("node1 gpu:8 gpu:2(IDX:0-1) 32/96/0/128 mixed")
''').lstrip()


def install_fake_slurm(tmp: Path) -> Path:
    b = tmp / "fakebin"
    b.mkdir(exist_ok=True)
    src = b / "_fake_slurm.py"
    src.write_text(FAKE_SLURM)
    for prog in ("sbatch", "squeue", "scancel", "sinfo"):
        p = b / prog
        if not p.exists():
            p.symlink_to(src)
    src.chmod(0o755)
    os.environ["FAKE_SLURM_DB"] = str(tmp / "slurm.json")
    os.environ["PATH"] = f"{b}{os.pathsep}{os.environ['PATH']}"
    return tmp / "slurm.json"


def tmpdir():
    return Path(tempfile.mkdtemp(prefix="gpufarm-test-"))
