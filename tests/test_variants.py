import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run
from step_state import write_json
import webui


class VariantTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "comfy_extras").mkdir()
        (self.root / "comfy_extras/nodes_minimax_h3.py").touch()
        (self.root / "nodes.py").touch()
        self.runs = self.root / "runs"
        self.source = self.runs / "base"
        self.source.mkdir(parents=True)
        self.cfg = dict(prompt="蒲公英种子在风中飞舞。", weights=run.FILES, pipeline=1,
                        profile="fast", size=[1344, 768, 39], seed=31, crf=13,
                        encode_device="gpu", images=["a"*64, "b"*64])
        write_json(self.source / "job.json", self.cfg)
        self.features = [("encode", "conditioning.pt"), ("keyframes", "keyframes.pt")]
        for stage, name in self.features:
            f = self.source / name
            f.write_bytes(stage.encode("ascii"))
            write_json(self.source / (stage+".json"), {"sha256": run.digest(f)})
        (self.source / "video.mp4").write_bytes(b"original")

    def invoke(self, name, *options):
        out = self.runs / name
        argv = ["run.py", "--comfy", str(self.root), "--variant-of", str(self.source),
                "--out", str(out), "--no-cache", *options]
        calls = []

        def worker(cmd, **kw):
            stage = cmd[3]
            calls.append(stage)
            self.assertEqual(kw["env"]["H3_INPUTS"], "[]")
            self.assertEqual(kw["env"]["H3_FIRST"], "{}")
            (out / run.ARTIFACTS[run.STAGES.index(stage)]).write_bytes(stage.encode())

        with patch("sys.argv", argv), patch("run.subprocess.run", side_effect=worker), \
                patch("run.video_check"), patch("run.check_models"), \
                patch("run.gpu_slot", return_value=contextlib.nullcontext()), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run.main()
        self.assertEqual(calls, ["sample", "decode"])
        return out, json.loads((out / "job.json").read_text(encoding="utf8"))

    def test_legacy_input_only_history_is_usable_without_images(self):
        self.assertTrue(webui.scan_history(self.runs)[0]["can_variant"])
        out, job = self.invoke("new", "--profile", "standard", "--seed", "0")
        self.assertEqual(job.get("profile", "standard"), "standard")
        self.assertEqual(job["seed"], 0)
        for key in ("prompt", "size", "images", "crf"):
            self.assertEqual(job[key], self.cfg[key])
        for stage, name in self.features:
            self.assertEqual(run.digest(out / name), run.digest(self.source / name))
            stats = json.loads((out / (stage+".json")).read_text())
            self.assertEqual(stats["source"], "run")
        self.assertEqual(run.recovery_source(out), job)
        self.assertEqual((self.source / "video.mp4").read_bytes(), b"original")
        self.assertFalse((self.source / "recovery.json").exists())
        self.source = out
        _, newer = self.invoke("third", "--profile", "detail")
        self.assertEqual(newer["seed"], 0)
        self.assertEqual(newer["profile"], "detail")

    def test_refuses_mismatched_inputs_or_unsupported_overrides(self):
        for flags in [("--size", "512x288x39"), ("--prompt", "other"), ("--first-frame", "new.png"),
                      ("--encode-device", "cpu"), ("--from-run", str(self.source))]:
            with self.assertRaises(SystemExit):
                self.invoke("rejected", *flags)
        (self.source / "keyframes.pt").write_bytes(b"unexpected")
        with self.assertRaises(SystemExit):
            self.invoke("rejected")
        self.assertFalse((self.runs / "rejected").exists())

    def test_web_input_rules_and_command(self):
        args = dict(variant_of="base", profile="standard", seed="1234")
        for bad in ({"from_run": "base"}, {"prompt": "override"}, {"width": 1920},
                    {"first_frame": "wrong"}, {"variant_of": "../base"}):
            with self.assertRaises(ValueError):
                webui.resolve_export(self.runs, dict(args, **bad))
        mgr = webui.JobManager(str(self.root), str(self.root), self.runs)
        with patch("webui.validate_paths", return_value=(self.root, self.root)) as paths, \
                patch("webui.save_local_config"), patch("webui.threading.Thread") as thread:
            mgr.start(args)
            self.assertFalse(paths.call_args.kwargs["decode_only"])
            cmd = thread.call_args.kwargs["args"][0]
        self.assertEqual(cmd[cmd.index("--variant-of")+1], str(self.source.resolve()))
        self.assertEqual(cmd[cmd.index("--seed")+1], "1234")
        self.assertNotIn("--size", cmd)
        self.assertNotIn("--prompt", cmd)
        self.assertNotIn("--first-frame", cmd)
        self.assertEqual(cmd[cmd.index("--profile")+1], "standard")
