import argparse
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run


class PipelineTests(unittest.TestCase):
    def setUp(self):
        # These tests stub every CUDA subprocess. Do not contend with a real render.
        lock = patch("run.gpu_slot", return_value=nullcontext())
        lock.start()
        self.addCleanup(lock.stop)

    def test_sizes(self):
        for size in ("320x192x5", "512x288x22", "1344x768x124"):
            self.assertEqual(run.parse_size(size), tuple(map(int, size.split("x"))))
        for size in ("1344x768x120", "0x0x5", "33x32x5", "1344x1344x124", "720p"):
            with self.assertRaises(argparse.ArgumentTypeError):
                run.parse_size(size)

    def test_manifest(self):
        self.assertEqual(sum(i["size"] for i in run.FILES.values()), 41424780343)
        for key, item in run.FILES.items():
            self.assertEqual(Path(item["path"]).parts[0], key)
            self.assertEqual(len(bytes.fromhex(item["sha256"])), 32)

    def test_reference_video(self):
        clip = run.HERE / "examples/leaf.mp4"
        self.assertEqual(run.digest(clip), "67389f4cc18e725fa9402ea74379bc4872f1e8aaa638108e20f611938ad5ba3d")
        run.video_check(clip, (1344, 768, 124))

    def test_resume(self):
        self.exercise_resume(0)

    def test_first_frame(self):
        self.exercise_resume(1)

    def test_both_frames(self):
        self.exercise_resume(2)

    def test_tail_only(self):
        with patch("sys.argv", ["run.py", "--comfy", ".", "--last-frame", "x.jpg"]):
            with self.assertRaises(SystemExit):
                run.main()

    def exercise_resume(self, images):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "output"
            (root / "comfy_extras").mkdir()
            (root / "comfy_extras/nodes_minimax_h3.py").touch()
            (root / "nodes.py").touch()
            calls = []

            def fake(cmd, **kwargs):
                if cmd[1] == "-c":
                    return
                stage = cmd[3]
                calls.append(stage)
                file = "keyframes.pt" if stage == "keyframes" else run.ARTIFACTS[run.STAGES.index(stage)]
                (out / file).write_bytes(stage.encode())

            argv = ["run.py", "--comfy", tmp, "--out", str(out), "--no-cache"]
            expected = list(run.STAGES)
            if images:
                from PIL import Image
                expected.insert(1, "keyframes")
                for i, option in enumerate(["--first-frame", "--last-frame"][:images]):
                    image = root / f"image {i}.png"
                    Image.new("RGB", (64, 32), (i, 5, 10)).save(image)
                    argv.extend([option, str(image)])
            with patch("sys.argv", argv), patch("run.check_models"), patch("run.video_check"), \
                    patch("run.subprocess.run", side_effect=fake):
                run.main()
                self.assertEqual(calls, expected)
                calls.clear()
                argv.append("--resume")
                run.main()
                self.assertFalse(calls)
                (out / "latent.pt").write_bytes(b"bad")
                run.main()
                self.assertEqual(calls, ["sample", "decode"])
                if images:
                    Image.new("RGB", (64, 32), "blue").save(image)
                else:
                    argv.extend(["--seed", "32"])
                with self.assertRaises(SystemExit):
                    run.main()

    def test_cross_task_cache_invalidation_recovery_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            (root / "comfy_extras").mkdir()
            (root / "comfy_extras/nodes_minimax_h3.py").touch()
            (root / "nodes.py").touch()
            (root / "comfyui_version.py").write_text('__version__ = "0.42.1"\n', encoding="utf8")

            from PIL import Image
            img_a = root / "secret_dir_first.png"
            img_b = root / "secret_dir_last.png"
            Image.new("RGB", (64, 32), (10, 20, 30)).save(img_a)
            Image.new("RGB", (64, 32), (40, 50, 60)).save(img_b)
            secret_prompt = "PRIVATE_PROMPT_TOKEN_98765"

            calls = []

            def fake(cmd, **kwargs):
                if cmd[1] == "-c":
                    return
                stage = cmd[3]
                out_dir = Path(cmd[4])
                calls.append((stage, cmd))
                file = "keyframes.pt" if stage == "keyframes" else run.ARTIFACTS[run.STAGES.index(stage)]
                (out_dir / file).write_bytes(f"{stage}:{out_dir.name}".encode())

            def invoke(out_name, *, prompt=secret_prompt, size="320x192x5", seed="31",
                       first=img_a, last=img_b, encode_device="gpu", no_cache=False):
                calls.clear()
                argv = ["run.py", "--comfy", tmp, "--out", str(root / out_name),
                        "--cache-dir", str(cache_dir), "--prompt", prompt,
                        "--size", size, "--seed", seed, "--encode-device", encode_device,
                        "--first-frame", str(first), "--last-frame", str(last)]
                if no_cache:
                    argv.append("--no-cache")
                with patch("sys.argv", argv), patch("run.check_models"), patch("run.video_check"), \
                        patch("run.subprocess.run", side_effect=fake):
                    run.main()
                return [stage for stage, _ in calls]

            # 1. Cold start populates cache (GPU encode uses --reserve-vram, not --novram)
            ran = invoke("run1")
            self.assertEqual(ran, ["encode", "keyframes", "sample", "decode"])
            self.assertIn("--reserve-vram", calls[0][1])

            # Privacy check: cache JSON must not store raw prompt or image paths
            meta_files = list(cache_dir.rglob("*.json"))
            self.assertEqual(len(meta_files), 4)
            for mf in meta_files:
                text = mf.read_text(encoding="utf8")
                self.assertNotIn(secret_prompt, text)
                self.assertNotIn("secret_dir_first", text)
                self.assertNotIn("secret_dir_last", text)

            self.assertEqual(invoke("same_run"), [])
            # 2. Seed change hits both encode and keyframes caches
            self.assertEqual(invoke("run2", seed="32"), ["sample", "decode"])

            # 3. Prompt change misses encode, but still hits keyframes cache
            self.assertEqual(invoke("run3", prompt="Different motion prompt"), ["encode", "sample", "decode"])

            # 4. Frame count change hits encode cache, misses keyframes cache (index depends on count)
            self.assertEqual(invoke("run4", size="320x192x22"), ["keyframes", "sample", "decode"])

            # 5. Swapping image order misses both encode and keyframes caches
            self.assertEqual(invoke("run5", first=img_b, last=img_a), ["encode", "keyframes", "sample", "decode"])

            # 6. Switching encode device to cpu misses encode cache (and uses --novram)
            ran_cpu = invoke("run6", encode_device="cpu")
            self.assertEqual(ran_cpu, ["encode", "sample", "decode"])
            self.assertIn("--novram", calls[0][1])

            # 7. Crash recovery: corrupt cached .pt file is automatically evicted and recomputed
            for pt in (cache_dir / "encode").glob("*.pt"):
                pt.write_bytes(b"corrupted")
            self.assertEqual(invoke("run7", seed="33"), ["encode", "sample", "decode"])

            # 8. --no-cache bypasses cache completely
            self.assertEqual(invoke("run8", seed="34", no_cache=True), ["encode", "keyframes", "sample", "decode"])


if __name__ == "__main__":
    unittest.main()
