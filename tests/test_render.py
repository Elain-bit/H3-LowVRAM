import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import run
import webui
from inspect_run import inspect
from render_options import RECIPES, canvas, default_prompt, export_size, render_flags, video_filters


class RenderTests(unittest.TestCase):
    def test_sizes_and_filters(self):
        for w, h in [(1920, 1080), (1080, 1920)]:
            size = run.parse_size(f"{w}x{h}x124")
            self.assertEqual(sorted(canvas(size)[:2]), [1088, 1920])
            self.assertEqual(video_filters(size), f"crop={w}:{h}")
            with self.assertRaises(ValueError):
                export_size(size, True)
        for invalid in ("1920x1080x24", "1920x1088x124", "1080x1080x39", "1080x1919x5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                run.parse_size(invalid)
        self.assertFalse(video_filters((1344, 768, 22)))
        self.assertEqual(export_size((768, 1344, 22), True), (1080, 1920, 22))
        self.assertIn("lanczos", video_filters((1344, 768, 39), True))

    def test_real_filter_geometry(self):
        for size, upscale in [((1920, 1080, 5), False), ((1080, 1920, 5), False),
                              ((1344, 768, 5), True), ((768, 1344, 5), True)]:
            w, h, n = canvas(size)
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "video.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=green:s={w}x{h}:r=24",
                                "-frames:v", str(n), "-vf", video_filters(size, upscale),
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
                run.video_check(path, export_size(size, upscale))
                (Path(tmp) / "job.json").write_text(json.dumps(dict(size=size, upscale=upscale)))
                info = inspect(Path(tmp))
                self.assertEqual(info["identical_pairs"], 4)
                self.assertEqual(info["canvas"], canvas(size))
                self.assertEqual(info["delivery"], export_size(size, upscale))

    def test_options(self):
        self.assertEqual(render_flags({}), ["--profile", "standard"])
        for bad in [{"profile": "bad"}, {"crf": 9}, {"crf": 24}, {"width": 320, "upscale": True}]:
            with self.assertRaises(ValueError):
                render_flags(bad)
        for i in range(3):
            self.assertRegex(default_prompt(i), "[一-龥]")
        self.assertEqual((RECIPES["standard"].steps, RECIPES["standard"].lora), (4, 1.0))

    def test_keyframe_position_and_encode_dependencies(self):
        cfg = dict(size=(512, 288, 22), pipeline=1, encode_device="gpu",
                   prompt="春天", weights=run.FILES)
        for images in [[], ["first"], ["first", "last"]]:
            a = dict(cfg, images=images)
            b = dict(a, size=(512, 288, 39))
            c = dict(a, size=(1344, 768, 124))
            def key(job, stage):
                return run.cache_key(stage, job, "test")
            self.assertEqual(key(a, "encode"), key(b, "encode"))
            self.assertEqual(key(a, "encode") == key(c, "encode"), not images)
            self.assertEqual(key(a, "keyframes") == key(b, "keyframes"), len(images) < 2)

    def test_prompt_file_and_stage_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch('run.gpu_slot', return_value=contextlib.nullcontext()):
            root = Path(tmp)
            (root / "nodes.py").touch()
            (root / "comfy_extras").mkdir()
            (root / "comfy_extras/nodes_minimax_h3.py").touch()
            prompt = root / "镜头.txt"
            prompt.write_text("池塘边，叶片缓缓落水。\n镜头固定。", encoding="utf-8-sig")
            cache = root / "cache"
            calls = []

            def fake(cmd, **kwargs):
                stage, folder = cmd[3], Path(cmd[4])
                calls.append(stage)
                name = run.ARTIFACTS[run.STAGES.index(stage)]
                (folder / name).write_bytes((stage + folder.name).encode())

            def invoke(name, *options, size="1344x768x124"):
                calls.clear()
                argv = ["run.py", "--comfy", tmp, "--out", str(root / name), "--cache-dir", str(cache),
                        "--prompt-file", str(prompt), "--size", size, *options]
                with patch("sys.argv", argv), patch("run.check_models"), patch("run.video_check"), \
                        patch("run.subprocess.run", side_effect=fake):
                    run.main()
                cfg = json.loads((root / name / "job.json").read_text(encoding="utf8"))
                self.assertEqual(cfg["prompt"], prompt.read_text(encoding="utf-8-sig"))
                return list(calls)

            self.assertEqual(invoke("first"), list(run.STAGES))
            self.assertEqual(invoke("same"), [])
            self.assertEqual(invoke("crf", "--crf", "12"), ["decode"])
            self.assertEqual(invoke("upsized", "--upscale"), ["decode"])
            self.assertEqual(invoke("full", size="1920x1080x124"), ["sample", "decode"])
            self.assertEqual(invoke("fast", "--profile", "fast"), ["sample", "decode"])
            self.assertEqual(invoke("base", "--profile", "base"), ["sample", "decode"])
            self.assertEqual(invoke("detail", "--profile", "detail"), ["sample", "decode"])
            for p in (cache / "decode").glob("*.mp4"):
                p.write_bytes(b"broken")
            self.assertEqual(invoke("recover"), ["decode"])
            self.assertEqual(invoke("fresh", "--no-cache"), list(run.STAGES))

    def test_gpu_slot_released_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(RuntimeError), run.gpu_slot(root):
                with self.assertRaises(SystemExit), run.gpu_slot(root):
                    self.fail("second job should not be allowed")
                raise RuntimeError
            with run.gpu_slot(root):
                pass

    def test_serial_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = webui.JobManager(tmp, tmp, root)
            finished = threading.Event()
            commands = []
            original = mgr._run_batch

            def batch(*args):
                try:
                    original(*args)
                finally:
                    finished.set()

            def fake(cmd, **kwargs):
                commands.append(cmd)
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir()
                (out / "video.mp4").touch()
                return type("Proc", (), {"stdout": io.StringIO("Running sample\n"), "wait": lambda self: 0})()

            with patch("webui.validate_paths", return_value=(root, root)), patch("webui.save_local_config"), \
                    patch.object(mgr, "_run_batch", batch), patch("webui.subprocess.Popen", side_effect=fake):
                mgr.start({"prompt": "测试。", "seed": 100, "takes": 3, "profile": "detail", "upscale": True})
                self.assertTrue(finished.wait(5))
                self.assertEqual(mgr.snapshot()["status"], "done")
                self.assertEqual(mgr.snapshot()["sample_progress"]["total"], 6)
                self.assertEqual([c[c.index("--seed")+1] for c in commands], ["100", "101", "102"])
                self.assertTrue(all("测试。" in c and "--upscale" in c for c in commands))
                self.assertEqual(len(webui.scan_history(root)), 3)
                for bad in [{"takes": 0}, {"takes": 5}, {"takes": 2, "seed": 2**64 - 1}]:
                    with self.assertRaises(ValueError):
                        mgr.start(bad)
