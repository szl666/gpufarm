import os
import signal
import subprocess
import sys
import threading
import time
import unittest

from helpers import ROOT, make_site, tmpdir

from gpufarm import control, worker
from gpufarm.worker import Worker


def W(site, **kw):
    kw.setdefault("idle_exit_minutes", 0.02)  # leave ~1 s after the queue empties
    kw.setdefault("poll_interval", 0.2)
    kw.setdefault("progress_interval", 0.2)
    kw.setdefault("control_poll", 0.2)
    return Worker(site, **kw)


class WorkerTest(unittest.TestCase):
    def setUp(self):
        worker._stop.clear()
        self.tmp = tmpdir()
        self.site = make_site(self.tmp)
        self.q = self.site.queue()

    def test_failure_does_not_end_the_worker(self):
        self.q.add("a_bad", {"command": ["bash", "-c", "exit 3"], "priority": 1})
        self.q.add("b_good", {"command": ["bash", "-c", "echo hi {name}"], "priority": 2})
        W(self.site).run()
        self.assertTrue(self.q.is_done("b_good"))
        self.assertEqual(self.q.attempts("a_bad"), 3)   # retried up to max_attempts, then parked
        self.assertIn("hi b_good", (self.site.logs_dir / "tasks" / "b_good.log").read_text())

    def test_failed_task_is_retried_up_to_max_attempts(self):
        self.q.add("flaky", {"command": ["bash", "-c", "exit 1"], "max_attempts": 2})
        W(self.site).run()
        self.assertEqual(self.q.attempts("flaky"), 2)
        self.assertFalse(self.q.is_done("flaky"))

    def test_runner_fallback_and_env(self):
        runner = self.tmp / "runner.sh"
        runner.write_text('echo "task=$1 env=$FOO" > "$OUT"\n')
        self.site.cfg["fleet"]["runner"] = str(runner)
        out = self.tmp / "out.txt"
        self.q.add("r", {"env": {"FOO": "bar", "OUT": str(out)}})
        W(self.site).run()
        self.assertEqual(out.read_text().strip(), "task=r env=bar")

    def test_tempfail_releases_without_attempt(self):
        flag = self.tmp / "once"
        self.q.add("t", {"command": ["bash", "-c", f"[ -f {flag} ] && exit 0; touch {flag}; exit 75"]})
        W(self.site).run()
        self.assertTrue(self.q.is_done("t"))
        self.assertEqual(self.q.attempts("t"), 0)

    def test_preempt_releases_and_kills_group(self):
        pidf = self.tmp / "child.pid"
        self.q.add("long", {"command": ["bash", "-c", f"sleep 300 & echo $! > {pidf}; wait"]})
        w = W(self.site, idle_exit_minutes=0.01)

        def preempt():
            for _ in range(100):
                if pidf.exists():
                    break
                time.sleep(0.1)
            control.update(self.site.queue_dir, preempt_tasks=["long"])

        threading.Thread(target=preempt, daemon=True).start()
        w.run()   # preempted task is not taken straight back; worker idles out
        self.assertFalse(self.q.is_done("long"))
        self.assertEqual(self.q.attempts("long"), 0)
        self.assertNotIn("long", control.read(self.site.queue_dir)["preempt_tasks"])
        child = int(pidf.read_text())
        time.sleep(0.5)
        self.assertFalse(os.path.exists(f"/proc/{child}") and
                         open(f"/proc/{child}/stat").read().split()[2] != "Z",
                         "grandchild survived the preemption (orphan)")

    def test_stall_restart_then_fail(self):
        self.site.cfg["fleet"].update(stall_minutes=0.02, stall_action="restart", stall_max_restarts=1)
        self.q.add("quiet", {"command": ["sleep", "300"], "max_attempts": 1})
        W(self.site, idle_exit_minutes=0.01).run()
        stalls = (self.site.queue_dir / "stalls" / "quiet.json")
        self.assertTrue(stalls.exists())
        self.assertEqual(self.q.attempts("quiet"), 1)  # 2nd stall exceeded max_restarts=1

    def test_pause_holds_the_card(self):
        control.update(self.site.queue_dir, paused=True)
        self.q.add("x", {"command": ["true"]})
        W(self.site).run()  # exits on idle timeout without running anything
        self.assertFalse(self.q.is_done("x"))

    def test_missing_requirement_holds_the_card(self):
        self.q.add("x", {"command": ["true"]})
        W(self.site, require=[str(self.tmp / "env" / "bin" / "python")]).run()
        self.assertFalse(self.q.is_done("x"))

    def test_requires_and_partial(self):
        data = self.tmp / "data.bin"
        self.q.add("x", {"command": ["true"], "requires": [str(data)]})
        data.write_text("x")
        (self.tmp / "data.bin.partial").write_text("")
        W(self.site).run()
        self.assertFalse(self.q.is_done("x"))
        (self.tmp / "data.bin.partial").unlink()
        W(self.site).run()
        self.assertTrue(self.q.is_done("x"))

    def test_sigterm_releases_claim_and_kills_task(self):
        pidf = self.tmp / "child.pid"
        self.q.add("long", {"command": ["bash", "-c", f"sleep 300 & echo $! > {pidf}; wait"]})
        p = subprocess.Popen([sys.executable, str(ROOT / "bin" / "gpufarm"), "--config",
                              str(self.tmp / "config.json"), "worker", "--no-gpu-check"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for _ in range(100):
            if pidf.exists() and self.q.claimed():
                break
            time.sleep(0.1)
        self.assertEqual(self.q.claimed(), ["long"])
        p.send_signal(signal.SIGTERM)
        out = p.communicate(timeout=30)[0].decode()
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(self.q.claimed(), [])
        self.assertEqual(self.q.attempts("long"), 0)
        child = int(pidf.read_text())
        time.sleep(0.5)
        alive = os.path.exists(f"/proc/{child}") and open(f"/proc/{child}/stat").read().split()[2] != "Z"
        self.assertFalse(alive, "task grandchild survived SIGTERM")

    def test_exec_task_ignores_hold(self):
        from gpufarm.worker import exec_task

        self.q.add("big", {"command": ["true"]})
        self.q.hold("big", "exec")
        self.assertEqual(exec_task(self.site, "big"), 0)
        self.assertTrue(self.q.is_done("big"))


if __name__ == "__main__":
    unittest.main()
