import json
import os
import subprocess
import sys
import time
import unittest

from helpers import ROOT, install_fake_slurm, tmpdir


class MigrateTest(unittest.TestCase):
    """Site A: (fake) Slurm, the job sits PENDING.  Site B: bare box.  One
    `gpufarm watch` pass must verify inputs, cancel on A, mark it migrated,
    copy the run directory, register on B and start it there."""

    def setUp(self):
        self.tmp = tmpdir()
        self.db = install_fake_slurm(self.tmp)
        for s in ("A", "B"):
            (self.tmp / f"data{s}").mkdir()
            (self.tmp / f"data{s}" / "graphs.bin").write_bytes(b"same bytes")
        cfg = {
            "sites": {
                "A": {"scheduler": "slurm", "root": str(self.tmp / "A"),
                      "vars": {"runs": "{root}/runs", "data": str(self.tmp / "dataA")},
                      "slurm": {"default_time": "1:00:00"}},
                "B": {"scheduler": "local", "root": str(self.tmp / "B"),
                      "vars": {"runs": "{root}/runs", "data": str(self.tmp / "dataB")},
                      "local": {"gpus": [0], "nvidia_smi": False}},
            },
            "watch": {"sites": ["A"], "fallback": {"A": ["B"]}, "pending_limit": "1s",
                      "interval": "1s", "daemons": []},
        }
        self.cfgp = self.tmp / "config.json"
        self.cfgp.write_text(json.dumps(cfg))

    def gf(self, *args, input=None):
        return subprocess.run([sys.executable, str(ROOT / "bin" / "gpufarm"), "--config", str(self.cfgp), *args],
                              capture_output=True, text=True, input=input, env=os.environ, timeout=120)

    def test_watch_migrates_a_stuck_job(self):
        for s in ("A", "B"):
            self.assertEqual(self.gf("--site", s, "init").returncode, 0)
        r = self.gf("--site", "A", "job", "add", "f0", "--done-when", "{runs}/f0/DONE",
                    "--resume-from", "{runs}/f0/last.ckpt", "--sync", "{runs}/f0",
                    "--verify", "{data}/graphs.bin", "--submit",
                    "--", "bash", "-c", "sleep 20; touch {runs}/f0/DONE")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("REFUSED", r.stdout)          # no checkpoint yet and not fresh
        ck = self.tmp / "A" / "runs" / "f0"
        ck.mkdir(parents=True)
        (ck / "last.ckpt").write_text("epoch 41")
        r = self.gf("--site", "A", "keepalive", "tick", "--no-debounce")
        self.assertIn("RESUBMITTED", r.stdout, r.stdout + r.stderr)
        time.sleep(2)
        # inputs differ -> must refuse
        (self.tmp / "dataB" / "graphs.bin").write_bytes(b"rebuilt")
        r = self.gf("watch", "--ticks", "1")
        self.assertIn("ABORT", r.stdout, r.stdout + r.stderr)
        self.assertEqual(len(json.loads(self.db.read_text())["jobs"]), 1)
        # identical inputs -> migrate
        (self.tmp / "dataB" / "graphs.bin").write_bytes(b"same bytes")
        r = self.gf("watch", "--ticks", "1")
        out = r.stdout + r.stderr
        self.assertIn("done", out)
        self.assertEqual(json.loads(self.db.read_text())["jobs"], [], out)
        self.assertEqual((self.tmp / "B" / "runs" / "f0" / "last.ckpt").read_text(), "epoch 41")
        rows = json.loads(self.gf("--site", "B", "job", "list", "--json").stdout)
        self.assertEqual(rows[0]["name"], "f0")
        self.assertEqual(rows[0]["queue"][0]["state"], "R", out)
        # A must not bring it back
        r = self.gf("--site", "A", "keepalive", "tick", "--no-debounce")
        self.assertIn("migrated to B", r.stdout)
        self.assertEqual(json.loads(self.db.read_text())["jobs"], [])
        self.gf("--site", "B", "job", "cancel", "f0", "--disable")


if __name__ == "__main__":
    unittest.main()
