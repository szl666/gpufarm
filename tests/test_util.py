import os
import subprocess
import sys
import time
import unittest

from helpers import ROOT, make_site, tmpdir

from gpufarm import control, daemon
from gpufarm.util import MkdirLock, TemplateError, expand, parse_duration


class UtilTest(unittest.TestCase):
    def test_expand(self):
        v = {"runs": "/r", "name": "x"}
        self.assertEqual(expand("{runs}/{name}.pt", v), "/r/x.pt")
        self.assertEqual(expand("echo ${HOME} {{literal}}", v), "echo ${HOME} {literal}")
        self.assertEqual(expand(["a", "{name}"], v), ["a", "x"])
        with self.assertRaises(TemplateError):
            expand("{nope}", v)

    def test_comments_outside_strings_only(self):
        import json
        from gpufarm.util import strip_json_comments

        text = '{"url": "http://x/#a", # trailing\n // whole line\n "q": "say \\"#\\""}'
        self.assertEqual(json.loads(strip_json_comments(text)), {"url": "http://x/#a", "q": 'say "#"'})

    def test_parse_duration(self):
        self.assertEqual(parse_duration("1-12:00:00"), 129600)
        self.assertEqual(parse_duration("14:00:00"), 50400)
        self.assertEqual(parse_duration("90m"), 5400)
        self.assertIsNone(parse_duration("UNLIMITED"))
        self.assertIsNone(parse_duration("0"))

    def test_lock_release_only_by_owner(self):
        d = tmpdir() / "l"
        a = MkdirLock(d)
        self.assertTrue(a.acquire())
        b = MkdirLock(d)
        self.assertFalse(b.acquire())
        # a dies "uncleanly": simulate b stealing after staleness
        old = time.time() - 10000
        os.utime(d / "owner.json", (old, old))
        a2 = MkdirLock(d, stale_after=60)
        self.assertTrue(a2.acquire())
        a.release()                 # the old owner must NOT remove the new lock
        self.assertTrue(d.exists())
        a2.release()
        self.assertFalse(d.exists())

    def test_dead_pid_lock_is_stale(self):
        d = tmpdir() / "l"
        p = subprocess.Popen([sys.executable, "-c", "import sys;sys.path.insert(0,%r);"
                              "from gpufarm.util import MkdirLock;l=MkdirLock(__import__('pathlib').Path(%r));"
                              "l.acquire()" % (str(ROOT), str(d))])
        p.wait()
        self.assertTrue(d.exists())
        self.assertTrue(MkdirLock(d).acquire())


class ControlTest(unittest.TestCase):
    def test_refuses_non_queue(self):
        with self.assertRaises(control.NotAQueue):
            control.write(tmpdir() / "nothing", {})
        with self.assertRaises(control.NotAQueue):
            control.write(__import__("pathlib").Path("relative/queue"), {})

    def test_cli_reports_what_is_on_disk(self):
        tmp = tmpdir()
        make_site(tmp)
        r = subprocess.run([sys.executable, str(ROOT / "bin" / "gpufarm"), "--config", str(tmp / "config.json"),
                            "control", "--target", "5", "--pause"], capture_output=True, text=True)
        self.assertIn("on disk now: target_gpus=5", r.stdout, r.stderr)
        self.assertIn("paused=True", r.stdout)


class DaemonTest(unittest.TestCase):
    def test_start_check_stop(self):
        tmp = tmpdir()
        site = make_site(tmp, keepalive={"interval": 2})
        cfg = str(tmp / "config.json")
        gf = [sys.executable, str(ROOT / "bin" / "gpufarm"), "--config", cfg]
        r = subprocess.run(gf + ["daemon", "start", "keepalive"], capture_output=True, text=True, timeout=60)
        self.assertIn("started", r.stdout, r.stdout + r.stderr)
        self.assertTrue(daemon.check(site, "keepalive")["alive"])
        r = subprocess.run(gf + ["daemon", "start", "keepalive"], capture_output=True, text=True, timeout=60)
        self.assertIn("already alive", r.stdout)
        subprocess.run(gf + ["daemon", "stop", "keepalive"], capture_output=True, text=True, timeout=60)
        self.assertFalse(daemon.check(site, "keepalive")["alive"])


if __name__ == "__main__":
    unittest.main()
