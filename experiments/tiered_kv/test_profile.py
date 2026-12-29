"""Run directly with Python from the repository root. No model required."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

from launch import ROOT, configuration, select

sys.path.insert(0, str(ROOT))
from serve.engine.anonymous_kv import kv_files


class ProfileTests(unittest.TestCase):
    def test_boundaries(self):
        with self.assertRaises(ValueError):
            select(4, 65536)
        with self.assertRaises(ValueError):
            select(1, 10239)
        self.assertEqual(select(1, 10240).mode, "gpu")
        for slots, minimum, threshold in [(8, 17568, 26048), (12, 20768, 31744)]:
            with self.assertRaises(ValueError):
                select(slots, minimum - 1)
            previous = 0
            for free in range(minimum, threshold):
                plan = select(slots, free)
                self.assertEqual(plan.mode, "ssd")
                self.assertGreaterEqual(plan.spare, 4352)
                self.assertGreaterEqual(plan.host_mib, previous)
                self.assertGreater(plan.host_mib, 0)
                self.assertEqual(plan.host_mib % (20 * slots), 0)
                previous = plan.host_mib
            self.assertEqual(select(slots, threshold).mode, "ram")

    def test_full_residency_profile(self):
        for free in (31744, 30848):
            profile = select(12, free)
            opts, env = configuration(profile, 12, ROOT)
            self.assertEqual(opts[opts.index("--expert-cache") + 1], "10240")
            self.assertEqual(opts[opts.index("--prefill") + 1], "2048")
            self.assertEqual(opts[opts.index("--prompt-cache") + 1], "0")
            self.assertEqual(env["BKV_BITS"], "8")
            self.assertEqual(env["BKV_ELASTIC_INDEX"], "1")
            self.assertEqual(env["BKV_RAM_GROW"], "1")
            if free == 31744:
                self.assertEqual(env["BKV_DIRECT_CUT"], "112")
                self.assertNotIn("--kv-disk", opts)
            else:
                self.assertEqual(env["BKV_HOST_MIB"], "5280")
                self.assertEqual(env["BKV_MAIN_NEURAL"], "1")
                self.assertEqual(env["BKV_PF_LIMIT"], "2")
                self.assertEqual(env["BKV_HOST_GROW"], "1")
                self.assertIn("--kv-disk", opts)

    def test_disk_exercise(self):
        self.assertEqual(select(12, 48000, force_ssd=True).host_mib, 7440)
        self.assertEqual(select(12, 30848, force_ssd=True).host_mib, 5280)
        with self.assertRaises(ValueError):
            select(1, 48000, force_ssd=True)

    def test_scratch_is_opt_in(self):
        with self.assertRaises(ValueError):
            configuration(select(12, 26048), 12, None)
        for slots in (1, 8, 12):
            options, env = configuration(select(slots, 48000), slots, None)
            self.assertNotIn("--kv-disk", options)
            with kv_files(options, env) as result:
                self.assertNotIn("pass_fds", result)
            self.assertEqual(env["BKV_REQUIRED_SLOTS"], str(slots))

    def test_anonymous_files(self):
        # Opt in explicitly. The test creates sparse files with no payload.
        scratch = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else os.getenv("BKV_TEST_SCRATCH")
        if not scratch:
            self.skipTest("Pass a scratch parent directory to run the filesystem test")
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            plan = select(12, 26048)
            self.assertEqual(plan.host_mib, 2880)
            options, env = configuration(plan, 12, Path(tmp))
            with self.assertRaises(OSError):
                with kv_files(options, dict(env, KV_ENDPOINT="other")):
                    self.fail("Unexpected endpoint accepted")
            with kv_files(options, env) as result:
                fds = result["pass_fds"]
                self.assertEqual(len(fds), 2)
                self.assertNotEqual(os.fstat(fds[0]).st_ino, os.fstat(fds[1]).st_ino)
                for fd in fds:
                    self.assertEqual(os.fstat(fd).st_nlink, 0)
                    self.assertEqual(os.fstat(fd).st_size, 8053063680)
            for fd in fds:
                with self.assertRaises(OSError):
                    os.fstat(fd)
            self.assertEqual(os.listdir(tmp), [])


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
