import json
import os
import subprocess
import sys
import time
import unittest

from helpers import ROOT, install_fake_slurm, make_site, tmpdir

from gpufarm import jobs
from gpufarm.backends import NoCapacity
from gpufarm.backends.slurm import gpu_count, parse_sinfo, parse_squeue


class ParseTest(unittest.TestCase):
    def test_gpu_count(self):
        self.assertEqual(gpu_count("gres/gpu:1"), 1)
        self.assertEqual(gpu_count("gres:gpu:rtx_4090_d:4"), 4)
        self.assertEqual(gpu_count("N/A"), 0)
        self.assertEqual(gpu_count("gpu:a100:2(IDX:0-1)"), 2)

    def test_squeue(self):
        now = time.mktime(time.strptime("2026-11-20T12:00:00", "%Y-%m-%dT%H:%M:%S"))
        rows = parse_squeue("11|w-1|RUNNING|gres/gpu:1|None|2026-11-20T10:00:00|2026-11-21T10:00:00|n1|2:00:00\n"
                            "12|ddp|PENDING|gres/gpu:4|JobHeldUser|2026-11-20T11:00:00|N/A||0:00\n"
                            "13|f3|PENDING|gres/gpu:1|Resources|2026-11-20T11:30:00|N/A||0:00\n", now=now)
        self.assertEqual([r["state"] for r in rows], ["R", "PD", "PD"])
        self.assertTrue(rows[1]["held"])
        self.assertFalse(rows[2]["held"])
        self.assertAlmostEqual(rows[2]["pending_seconds"], 1800)
        self.assertIsNone(rows[0]["pending_seconds"])

    def test_sinfo_cpu_bound(self):
        text = ("n1 gpu:rtx:8(S:0-1) gpu:rtx:4(IDX:0-3) 112/16/0/128 mixed\n"
                "n2 gpu:rtx:8 gpu:rtx:0 0/128/0/128 idle\n"
                "n3 gpu:rtx:8 gpu:rtx:0 0/128/0/128 drained\n")
        self.assertEqual(parse_sinfo(text), 12)
        # four idle cards on n1 but only 16 idle CPUs = one 16-CPU job
        self.assertEqual(parse_sinfo(text, cpus_per_gpu_job=16), 1 + 8)


class LocalBackendTest(unittest.TestCase):
    def test_reservation_and_cancel(self):
        tmp = tmpdir()
        site = make_site(tmp)
        be = site.backend()
        a = be.submit(name="a", command=["sleep", "60"], gpus=1)
        b = be.submit(name="b", command=["sleep", "60"], gpus=1)
        mine = {j["name"]: j for j in be.list_mine()}
        self.assertEqual(sorted(mine), ["a", "b"])
        self.assertNotEqual(mine["a"]["gpu_indices"], mine["b"]["gpu_indices"])
        with self.assertRaises(NoCapacity):
            be.submit(name="c", command=["sleep", "60"], gpus=1)
        self.assertTrue(be.cancel(a))
        self.assertEqual([j["name"] for j in be.list_mine()], ["b"])
        c = be.submit(name="c", command=["sleep", "60"], gpus=1)
        be.cancel(b)
        be.cancel(c)
        self.assertEqual(be.list_mine(), [])

    def test_job_survives_parent_and_sees_its_gpu(self):
        tmp = tmpdir()
        site = make_site(tmp)
        out = tmp / "env.txt"
        be = site.backend()
        jid = be.submit(name="e", command=f"echo $CUDA_VISIBLE_DEVICES $GPUFARM_JOB_NAME > {out}", gpus=1)
        for _ in range(50):
            if out.exists() and out.read_text().strip():
                break
            time.sleep(0.1)
        self.assertEqual(out.read_text().split(), ["0", "e"])
        time.sleep(0.5)
        self.assertEqual(be.list_mine(), [])  # finished jobs are retired
        self.assertTrue((site.sub("local-jobs") / "ended" / f"{jid}.json").exists())


class FakeSlurmTest(unittest.TestCase):
    """The whole keepalive path through real sbatch/squeue/scancel binaries
    (stand-ins), as a user would drive it from the command line."""

    def setUp(self):
        self.tmp = tmpdir()
        self.db = install_fake_slurm(self.tmp)
        self.site = make_site(self.tmp, scheduler="slurm",
                              env_setup="export MODULE_LOADED=1")
        self.cfg = str(self.tmp / "config.json")

    def gf(self, *args, input=None):
        r = subprocess.run([sys.executable, str(ROOT / "bin" / "gpufarm"), "--config", self.cfg, *args],
                           capture_output=True, text=True, input=input, env=os.environ)
        return r

    def test_cli_register_kill_resume(self):
        ck = self.tmp / "state" / "runs" / "f0.ckpt"
        r = self.gf("job", "add", "f0", "--done-when", "{runs}/f0.done", "--resume-from", "{runs}/f0.ckpt",
                    "--fresh", "--time", "3:00:00", "--submit", "--", "python3", "train.py", "--fold", "0")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        db = json.loads(self.db.read_text())
        self.assertEqual([j["name"] for j in db["jobs"]], ["f0"])
        script = open(db["jobs"][0]["script"]).read()
        self.assertIn("#SBATCH --time=3:00:00", script)
        self.assertIn("#SBATCH --gres=gpu:1", script)
        self.assertNotIn("--cpus-per-task", script)        # site forbids it
        self.assertIn("export MODULE_LOADED=1", script)
        self.assertIn("exec python3 train.py --fold 0", script)
        # killed by someone else
        self.gf("job", "cancel", "f0")
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_text("epoch 7")
        self.gf("keepalive", "tick")
        self.assertEqual(json.loads(self.db.read_text())["jobs"], [])  # debounce tick
        r = self.gf("keepalive", "tick")
        self.assertIn("RESUBMITTED", r.stdout)
        self.assertEqual(len(json.loads(self.db.read_text())["jobs"]), 1)
        r = self.gf("job", "list", "--json")
        rows = json.loads(r.stdout)
        self.assertEqual(rows[0]["queue"][0]["state"], "PD")

    def test_unlimited_time_is_replaced(self):
        jobs.Registry(self.site).put({"name": "u", "command": ["true"], "done_when": ["{root}/u.done"],
                                      "fresh": True, "time": "UNLIMITED"})
        jobs.tick(self.site, no_debounce=True)
        db = json.loads(self.db.read_text())
        self.assertIn("#SBATCH --time=12:00:00", open(db["jobs"][0]["script"]).read())

    def test_claim_and_status(self):
        self.gf("control", "--target", "3", "--standby", "1")
        self.gf("add", "t1", "--", "true")
        r = self.gf("claim")
        self.assertIn("submit 4", r.stdout, r.stdout + r.stderr)
        r = self.gf("claim")
        self.assertIn("submit 0", r.stdout)        # its own pending workers fill the gap
        r = self.gf("status")
        self.assertIn("4 pending", r.stdout, r.stdout + r.stderr)
        r = self.gf("gpus", "--json")
        self.assertEqual(json.loads(r.stdout)["free"], 6)


if __name__ == "__main__":
    unittest.main()
