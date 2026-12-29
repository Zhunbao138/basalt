"""Run directly with Python from the repository root. No model required."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from launch import ROOT, available_pair_mib, configuration, select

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
                self.assertNotIn("BKV_PF_LIMIT", env)
                self.assertEqual(env["BKV_HOST_GROW"], "1")
                self.assertIn("--kv-disk", opts)

    def test_pair_requires_known_memory_on_both_gpus(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            with mock.patch("serve.util.vram.free_mib", side_effect=[15800, 15744]):
                self.assertEqual(available_pair_mib(), 15744)
            with mock.patch("serve.util.vram.free_mib", side_effect=[15800, None]):
                self.assertEqual(available_pair_mib(), 0)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,2"}):
            self.assertEqual(available_pair_mib(), 0)

    def test_elastic_ram_index(self):
        for host, gpu, bits, prefix in [(32255, 15744, 8, 4), (32256, 15743, 8, 4),
                                         (32256, 15744, 12, 2), (40000, 0, 8, 4)]:
            with self.subTest(host=host, gpu=gpu):
                plan = select(12, host, pair_mib=gpu)
                self.assertEqual(plan.mode, "ram")
                self.assertEqual((plan.bits, plan.index), (bits, prefix))
                self.assertGreaterEqual(plan.spare, 4352)
                opts, knobs = configuration(plan, 12, None)
                self.assertNotIn("--kv-disk", opts)
                self.assertEqual(knobs["BKV_INDEX_MIB"], str(prefix))
                self.assertEqual(knobs["BKV_BITS"], str(bits))
                self.assertEqual(knobs["BKV_DIRECT_CUT"], "112")
                self.assertEqual(knobs["BKV_ELASTIC_INDEX"], "1")
                self.assertEqual(opts[opts.index("--expert-cache") + 1], "10240")
        high = select(12, 40000, pair_mib=16000)
        self.assertEqual(select(12, 40000).spare - high.spare, 280)

    def test_ssd_selector_uses_int8(self):
        for plan in [select(12, 31743, pair_mib=16000), select(12, 40000, pair_mib=16000, force_ssd=True)]:
            self.assertEqual(plan.mode, "ssd")
            self.assertEqual((plan.bits, plan.index), (8, 4))
            _, knobs = configuration(plan, 12, ROOT)
            self.assertEqual(knobs["BKV_BITS"], "8")

    def test_disk_policy_boundaries(self):
        for free, steps, learned, prefetch in [(20768, 1, True, True), (30847, 21, True, True),
                                               (30848, 22, True, False), (35167, 30, True, False),
                                               (35168, 31, False, False), (48000, 31, False, False)]:
            with self.subTest(free=free):
                plan = select(12, free, pair_mib=16000, force_ssd=True)
                self.assertEqual(plan.host_mib, steps * 240)
                opts, env = configuration(plan, 12, ROOT)
                self.assertEqual(env["BKV_HOST_GROW"], "1")
                self.assertIn("--kv-disk", opts)
                self.assertEqual(env.get("BKV_MAIN_NEURAL"), "1" if learned else None)
                self.assertEqual(env.get("BKV_PF_LIMIT"), "2" if prefetch else None)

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
