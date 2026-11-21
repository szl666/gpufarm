import os
import threading
import time
import unittest

from helpers import FakeBackend, make_site, tmpdir

from gpufarm import jobs


class KeepaliveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir()
        self.site = make_site(self.tmp, keepalive={"debounce_ticks": 1})
        self.be = FakeBackend()
        self.reg = jobs.Registry(self.site)
        self.run = self.tmp / "state" / "runs" / "arm"
        self.run.mkdir(parents=True)

    def add(self, **kw):
        spec = {"name": "f0", "command": ["bash", "{root}/train.sh", "{name}"],
                "done_when": ["{runs}/arm/f0.done"], "resume_from": "{runs}/arm/f0.ckpt", "time": "2:00:00"}
        spec.update(kw)
        self.reg.put(spec, replace=True)
        return spec

    def tick(self, **kw):
        return jobs.tick(self.site, be=self.be, **kw)

    def test_refuses_without_checkpoint_unless_fresh(self):
        self.add()
        self.tick(); self.tick()
        self.assertEqual(self.be.submitted, [])
        self.assertIn("REFUSED", self.reg.state("f0")["last_message"])
        self.add(fresh=True)
        self.tick()                                  # refusals never served the debounce
        self.assertEqual(self.be.submitted, [])
        self.tick()
        self.assertEqual(len(self.be.submitted), 1)
        _, name, cmd, t = self.be.submitted[0]
        self.assertEqual(cmd[1], str(self.site.root) + "/train.sh")
        self.assertEqual(cmd[2], "f0")
        self.assertEqual(t, "2:00:00")

    def test_debounce_then_resubmit_after_kill(self):
        self.add()
        (self.run / "f0.ckpt").write_text("1")
        r = self.tick()
        self.assertEqual(r["jobs"]["f0"]["result"], "missing")
        self.tick()
        self.assertEqual(len(self.be.submitted), 1)
        self.tick()
        self.assertEqual(len(self.be.submitted), 1, "queued job must not be resubmitted")
        self.be.kill_all()                 # administrator cancels it
        (self.run / "f0.ckpt").write_text("2")
        os.utime(self.run / "f0.ckpt", (time.time() + 5, time.time() + 5))
        self.tick()                        # debounce
        self.tick()
        self.assertEqual(len(self.be.submitted), 2)

    def test_done_marker_stops_everything(self):
        self.add(fresh=True)
        (self.run / "f0.done").write_text("")
        self.tick(); self.tick()
        self.assertEqual(self.be.submitted, [])

    def test_checkpoint_vanished(self):
        self.add(fresh=True)
        (self.run / "f0.ckpt").write_text("1")
        self.tick(); self.tick()
        self.assertEqual(len(self.be.submitted), 1)
        self.be.kill_all()
        (self.run / "f0.ckpt").unlink()
        self.tick(); self.tick()
        self.assertEqual(len(self.be.submitted), 1)
        self.assertIn("gone", self.reg.state("f0")["last_message"])

    def test_fingerprint_drift(self):
        args = self.run / "ARGS.txt"
        self.add(fresh=True, fingerprint={"file": "{runs}/arm/ARGS.txt", "line": 1, "expect": "lr=1e-3"})
        self.tick(); self.tick()                 # first launch: file absent, fresh -> allowed
        self.assertEqual(len(self.be.submitted), 1)
        self.be.kill_all()
        args.write_text("lr=5e-4\n")
        (self.run / "f0.ckpt").write_text("1")
        self.tick(); self.tick()
        self.assertEqual(len(self.be.submitted), 1)
        self.assertIn("drift", self.reg.state("f0")["last_message"])

    def test_crash_loop_is_refused(self):
        self.add(fresh=True)
        for _ in range(12):
            self.tick(no_debounce=True)
            self.be.kill_all()             # dies at once, never writes a checkpoint
        self.assertEqual(len(self.be.submitted), 4)
        self.assertIn("without the checkpoint moving", self.reg.state("f0")["last_message"])
        self.reg.reset("f0")
        self.tick(no_debounce=True)
        self.assertEqual(len(self.be.submitted), 5)

    def test_duplicates_are_cancelled_keeping_oldest(self):
        self.add(fresh=True)
        self.be.submit(name="f0", command=["x"])
        self.be.submit(name="f0", command=["x"])
        self.be.submit(name="other", command=["x"])   # not registered: never touched
        self.be.submit(name="other", command=["x"])
        self.tick()
        names = sorted((j["id"], j["name"]) for j in self.be.jobs)
        self.assertEqual(names, [("101", "f0"), ("103", "other"), ("104", "other")])

    def test_migrated_is_skipped(self):
        self.add(fresh=True)
        jobs.cancel(self.site, "f0", migrated_to="elsewhere", be=self.be)
        self.tick(); self.tick()
        self.assertEqual(self.be.submitted, [])

    def test_concurrent_ticks_submit_once(self):
        self.add(fresh=True)
        st = self.reg.state("f0"); st["miss_ticks"] = 5; self.reg.save_state("f0", st)
        slow = FakeBackend()
        orig = slow.list_mine

        def lm():
            time.sleep(0.5)
            return orig()

        slow.list_mine = lm
        ts = [threading.Thread(target=lambda: jobs.tick(self.site, be=slow)) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(len(slow.submitted), 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.reg.put({"name": "x", "command": ["true"]})   # no done_when


if __name__ == "__main__":
    unittest.main()
