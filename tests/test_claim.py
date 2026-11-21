import unittest

from helpers import FakeBackend, make_site, tmpdir

from gpufarm import claim, control


def J(name, state, gpus=1, held=False):
    return {"id": name, "name": name, "state": state, "gpus": gpus, "held": held, "reason": ""}


def P(jobs, **kw):
    args = dict(prefix="gfw-", target=8, standby=2, gpw=1, count_other=True, policy="hold",
                claimable=50, claimed=0, free_gpus=None, local=False)
    args.update(kw)
    return claim.plan(jobs=jobs, **args)


class PlanTest(unittest.TestCase):
    def test_empty_fleet(self):
        self.assertEqual(P([])["submit"], 10)  # 8 to fill + 2 standby

    def test_pending_counts_toward_the_gap(self):
        jobs = [J(f"gfw-{i}", "PD") for i in range(10)]
        self.assertEqual(P(jobs)["submit"], 0)

    def test_multi_gpu_jobs_count_by_gpu(self):
        jobs = [J("ddp-a", "R", 4), J("gfw-1", "R"), J("gfw-2", "R")]
        p = P(jobs)
        self.assertEqual(p["room_gpus"], 2)
        self.assertEqual(p["submit"], 4)

    def test_held_jobs_reserve_nothing(self):
        jobs = [J("ddp-a", "PD", 4, held=True)]
        self.assertEqual(P(jobs)["room_gpus"], 8)
        jobs = [J("ddp-a", "PD", 4)]
        self.assertEqual(P(jobs)["room_gpus"], 4)

    def test_match_work_never_outgrows_the_queue(self):
        p = P([], policy="match-work", claimable=3, free_gpus=8)
        self.assertEqual(p["submit"], 3)
        p = P([J("gfw-1", "R"), J("gfw-2", "R")], policy="match-work", claimable=1, claimed=1, free_gpus=6)
        self.assertEqual(p["submit"], 0)  # the idle running worker takes the one task

    def test_no_standby_without_any_work(self):
        self.assertEqual(P([], claimable=0, claimed=0)["submit"], 8)        # hold: fill anyway
        self.assertEqual(P([], claimable=0, policy="match-work")["submit"], 0)

    def test_gpus_per_worker(self):
        self.assertEqual(P([], gpw=4, standby=0)["submit"], 2)


class TickTest(unittest.TestCase):
    def test_tick_submits_workers_with_worker_command(self):
        tmp = tmpdir()
        site = make_site(tmp, scheduler="local")
        control.update(site.queue_dir, target_gpus=2)
        be = FakeBackend()
        site.backend = lambda: be
        site.queue().add("t", {"command": ["true"]})
        r = claim.tick(site)
        self.assertEqual(len(r["submitted"]), 2)
        cmd = be.submitted[0][2]
        self.assertIn("worker", cmd)
        self.assertIn("--site", cmd)
        r = claim.tick(site)  # fake jobs are PD; local mode counts them? (local: no pending)
        control.update(site.queue_dir, paused=True)
        r = claim.tick(site)
        self.assertEqual(r["submitted"], [])


if __name__ == "__main__":
    unittest.main()
