import multiprocessing as mp
import os
import time
import unittest

from helpers import make_site, tmpdir  # noqa: F401

from gpufarm.queue import TaskQueue


def _drain(root, wid, out):
    q = TaskQueue(root)
    got = []
    while True:
        p = q.next_runnable(f"w{wid}", ready=lambda s: True)
        if p is None:
            break
        name, _ = p
        got.append(name)
        q.complete(name, {"worker": wid})
    out.put(got)


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir()
        self.q = TaskQueue(self.tmp / "q")

    def test_each_task_runs_once_under_concurrency(self):
        for i in range(40):
            self.q.add(f"t{i:02d}", {"command": ["true"]})
        out = mp.Queue()
        ps = [mp.Process(target=_drain, args=(self.q.root, i, out)) for i in range(12)]
        for p in ps:
            p.start()
        allgot = []
        for _ in ps:
            allgot += out.get(timeout=60)
        for p in ps:
            p.join()
        self.assertEqual(sorted(allgot), sorted(f"t{i:02d}" for i in range(40)))
        self.assertEqual(len(allgot), len(set(allgot)))

    def test_stale_claim_is_stolen_once(self):
        self.q.add("a", {"command": ["true"]})
        self.assertTrue(self.q.try_claim("a", "w1"))
        self.assertFalse(self.q.try_claim("a", "w2"))
        old = time.time() - 2000
        os.utime(self.q.claim_dir("a") / "heartbeat", (old, old))
        os.utime(self.q.claim_dir("a"), (old, old))
        self.assertTrue(self.q.try_claim("a", "w2"))
        self.assertEqual(self.q.claim_state("a")["worker"], "w2")
        self.assertTrue(list((self.q.root / "claims").glob("a.dead.*")))

    def test_hold_blocks_workers_but_not_exec(self):
        self.q.add("big", {"command": ["true"]})
        self.q.hold("big", "multi")
        self.assertIsNone(self.q.next_runnable("w", ready=lambda s: True))
        self.assertTrue(self.q.try_claim("big", "exec", ignore_holds=True))
        self.q.release("big")
        self.q.unhold("big")
        self.assertIsNotNone(self.q.next_runnable("w", ready=lambda s: True))

    def test_attempts_park_and_requeue(self):
        self.q.add("x", {"command": ["false"]})
        for _ in range(3):
            self.assertTrue(self.q.try_claim("x", "w"))
            self.q.fail("x", {"error": "boom"})
        self.assertFalse(self.q.try_claim("x", "w"))
        self.assertIsNotNone(self.q.requeue("x"))
        self.assertTrue(self.q.try_claim("x", "w"))

    def test_dependencies(self):
        self.q.add("a", {"command": ["true"]})
        self.q.add("b", {"command": ["true"], "depends_on": ["a"]})
        n, _ = self.q.next_runnable("w", ready=lambda s: True)
        self.assertEqual(n, "a")
        self.assertIsNone(self.q.next_runnable("w2", ready=lambda s: True))
        self.q.complete("a", {})
        n, _ = self.q.next_runnable("w", ready=lambda s: True)
        self.assertEqual(n, "b")

    def test_overbudget_fallback_takes_shortest(self):
        self.q.add("long", {"command": ["true"], "est_seconds": 900000})
        self.q.add("longer", {"command": ["true"], "est_seconds": 9000000})
        n, _ = self.q.next_runnable("w", ready=lambda s: True, budget_seconds=3600)
        self.assertEqual(n, "long")
        self.assertIsNone(self.q.next_runnable("w", ready=lambda s: True, budget_seconds=3600,
                                               overbudget_fallback=False))

    def test_fit_prefers_longest_that_fits(self):
        self.q.add("short", {"command": ["true"], "est_seconds": 60})
        self.q.add("mid", {"command": ["true"], "est_seconds": 3000})
        self.q.add("huge", {"command": ["true"], "est_seconds": 90000})
        n, _ = self.q.next_runnable("w", ready=lambda s: True, budget_seconds=3600)
        self.assertEqual(n, "mid")

    def test_malformed_spec_is_skipped(self):
        (self.q.root / "tasks" / "bad.json").write_text("{not json")
        self.q.add("good", {"command": ["true"]})
        n, _ = self.q.next_runnable("w", ready=lambda s: True)
        self.assertEqual(n, "good")
        self.assertIsNone(self.q.next_runnable("w", ready=lambda s: True))

    def test_summary(self):
        self.q.add("a", {"command": ["true"]})
        self.q.add("b", {"command": ["true"]})
        self.q.hold("b", "x")
        s = self.q.summary(lambda s: True)
        self.assertEqual((s["total"], s["held"], s["pending"], s["claimable"]), (2, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
