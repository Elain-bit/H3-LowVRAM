import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import run
from inspect_run import compare, inspect, viewer_pair, write_viewer
from render_options import render_flags
from video_export import ffmpeg_args, frame_bytes, frame_sink, frame_spool
import webui


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / "runs"
        self.cache = self.root / "cache"
        self.source = self.runs / "first"
        self.source.mkdir(parents=True)
        (self.root / "nodes.py").touch()
        (self.root / "comfy_extras").mkdir()
        (self.root / "comfy_extras/nodes_minimax_h3.py").touch()
        self.cfg = dict(prompt="溪水上的小纸船。", weights=run.FILES, pipeline=1, profile="detail",
                        size=[1344, 768, 5], seed=42, encode_device="gpu", images=["0" * 64])
        (self.source / "job.json").write_text(json.dumps(self.cfg), encoding="utf8")
        sample = self.source / "latent.pt"
        sample.write_bytes(b"sample with known digest")
        self.sha = run.digest(sample)
        (self.source / "sample.json").write_text(json.dumps({"sha256": self.sha}))
        self.workers = []
        self.real_run = subprocess.run

    def _fake_vae(self, cmd, **kwargs):
        # The only stub is model inference. Exercise both real FFmpeg streams.
        if not isinstance(cmd, list) or len(cmd) < 5 or not str(cmd[2]).endswith("worker.py"):
            return self.real_run(cmd, **kwargs)
        self.assertEqual(cmd[3], "decode")
        self.workers.append(cmd[3])
        out = Path(cmd[4])
        job = json.loads((out / "job.json").read_text(encoding="utf8"))
        width, height, n = job["size"]
        row = np.arange(width, dtype=np.uint16)
        pixels = np.zeros((height, width, 3), dtype=np.uint8)
        pixels[:, :, 0] = row % 251
        pixels[:, :, 1] = np.arange(height, dtype=np.uint16)[:, None] % 137
        with frame_sink(kwargs["env"]["H3_FRAME_SPOOL"]) as store, \
                subprocess.Popen(ffmpeg_args(job, out / "video.mp4"), stdin=subprocess.PIPE) as proc:
            for i in range(n):
                pixels[:, :, 2] = i * 40
                buf = memoryview(pixels).cast("B")
                proc.stdin.write(buf)
                store(buf)
            proc.stdin.close()
            self.assertEqual(proc.wait(), 0)
        return subprocess.CompletedProcess(cmd, 0)

    def invoke(self, name, *options):
        out = self.runs / name
        argv = ["run.py", "--from-run", str(self.source), "--comfy", str(self.root),
                "--out", str(out), "--cache-dir", str(self.cache), *options]
        self.workers.clear()
        with patch("sys.argv", argv), patch("run.gpu_slot", return_value=contextlib.nullcontext()), \
                patch("run.subprocess.run", side_effect=self._fake_vae), patch("run.check_models"), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run.main()
        return out

    def test_reexport_matches_cold_encode_including_1080p(self):
        cold = self.invoke("original")
        self.assertEqual(self.workers, ["decode"])
        self.assertEqual(run.digest(cold / "latent.pt"), self.sha)
        self.assertFalse((cold / "conditioning.pt").exists())
        self.assertFalse((cold / "keyframes.pt").exists())
        pixels = next((self.cache / "frames").glob("*.rgb"))
        self.assertEqual(pixels.stat().st_size, frame_bytes(self.cfg))
        warm = self.invoke("resized", "--upscale", "--crf", "12")
        self.assertFalse(self.workers)
        self.assertTrue(json.loads((warm / "decode.json").read_text())["reused_frames"])
        run.video_check(warm / "video.mp4", (1920, 1080, 5))
        fresh = self.invoke("cold", "--upscale", "--crf", "12", "--no-cache")
        self.assertEqual(self.workers, ["decode"])
        self.assertEqual(run.digest(warm / "video.mp4"), run.digest(fresh / "video.mp4"))
        reports = [inspect(warm), inspect(fresh)]
        self.assertIn("frames", reports[0]["reused"])
        self.assertTrue(reports[0]["export_only"])
        diff = compare([warm, fresh], reports)
        self.assertEqual(diff["different_yuv_frames"], 0)
        self.assertEqual(diff["luma_mae"], 0)
        self.assertNotIn("sampling_time_change_percent", diff)
        viewer = self.root / "check.html"
        pair = viewer_pair([warm, fresh], reports, diff, viewer)
        self.assertEqual(pair["a"]["url"], "runs/resized/video.mp4")
        pair["title"] = "测试</script><script>alert(1)</script>"
        write_viewer(viewer, [pair])
        html = viewer.read_text(encoding="utf8")
        self.assertNotIn(self.cfg["prompt"], html)
        self.assertNotIn(str(self.root), html)
        self.assertNotIn(pair["title"], html)
        self.assertIn("runs/resized/video.mp4", html)
        with self.assertRaises(FileExistsError):
            write_viewer(viewer, [pair])
        with self.assertRaises(ValueError):
            compare([cold, warm], [inspect(cold), reports[0]])
        compressed = self.invoke("more-compression", "--upscale", "--crf", "23")
        diff = compare([warm, compressed], [reports[0], inspect(compressed)])
        self.assertGreater(diff["different_yuv_frames"], 0)
        self.assertGreater(diff["luma_mae"], 0)
        again = self.invoke("same", "--upscale", "--crf", "12")
        self.assertFalse(self.workers)
        self.assertTrue(json.loads((again / "decode.json").read_text())["cached"])
        self.source = warm
        original = self.invoke("restore", "--no-upscale", "--crf", "13")
        self.assertEqual(run.digest(original / "video.mp4"), run.digest(cold / "video.mp4"))
        self.assertEqual(run.digest(self.source / "latent.pt"), self.sha)

    def test_rgb_cache_depends_on_vae_but_not_unrelated_weights(self):
        def key(stage="frames", **stamps):
            return run.render_key(stage, self.cfg, {"stamps": stamps}, {"sample": self.sha})
        self.assertEqual(key(vae=7), key(vae=7, diffusion_models=1, text_encoders=3, ffmpeg=8))
        self.assertNotEqual(key(vae=7), key(vae=8))
        self.assertNotEqual(key("decode", vae=7, ffmpeg=8), key("decode", vae=7, ffmpeg=9))

    def test_corrupt_raw_cache_recomputes_only_decode(self):
        self.invoke("prep")
        entry = next((self.cache / "frames").glob("*.rgb"))
        expected = run.digest(entry)
        with entry.open("r+b") as stream:
            stream.write(b"damage")
        out = self.invoke("fixed", "--crf", "20")
        self.assertEqual(self.workers, ["decode"])
        self.assertEqual(run.digest(entry), expected)
        self.assertFalse(json.loads((out / "decode.json").read_text()).get("reused_frames"))

    def test_opt_out_and_disk_pressure(self):
        self.invoke("no-frames", "--no-frame-cache")
        self.assertFalse((self.cache / "frames").exists())
        low = shutil.disk_usage(self.root)._replace(free=1024)
        with patch("video_export.shutil.disk_usage", return_value=low), frame_spool(self.cache, self.cfg) as path:
            self.assertIsNone(path)
        with frame_spool(self.cache, self.cfg) as spool:
            self.assertIsNotNone(spool)
        self.assertFalse(spool.exists())

    def test_invalid_sources_and_overrides(self):
        with self.assertRaises(SystemExit):
            self.invoke("new", "--seed", "34")
        with self.assertRaises(SystemExit):
            self.invoke("new", "--prompt", "改一下")
        with self.assertRaises(SystemExit):
            self.invoke("first")
        (self.source / "latent.pt").write_bytes(b"changed")
        with self.assertRaises(SystemExit):
            self.invoke("new")
        self.assertFalse((self.runs / "new").exists())

    def test_history_export_request(self):
        for name in ["../first", ".", "..", "sub/first", "x\\first", "", 32, None]:
            with self.assertRaises(ValueError):
                webui.resolve_export(self.runs, {"from_run": name})
        with self.assertRaises(ValueError):
            webui.resolve_export(self.runs, {"from_run": "first", "profile": "standard"})
        opts, folder = webui.resolve_export(self.runs, {"from_run": "first", "upscale": True,
                                                      "crf": 10, "cache_frames": False})
        self.assertEqual(folder, self.source.resolve())
        self.assertEqual(opts["width"], 1344)
        self.assertEqual(opts["profile"], "detail")
        self.assertEqual(render_flags(opts), ["--upscale", "--no-frame-cache", "--crf", "10"])


if __name__ == "__main__":
    unittest.main()
