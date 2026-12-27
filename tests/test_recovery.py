from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run
from step_state import PAUSED, PAUSE_REQUEST, StepState, release_steps, step_paths, write_json
import webui

try:
    import torch
except ImportError:
    torch = None


class RecoveryTests(unittest.TestCase):
    def test_dense_first_key_is_shared_only_by_compatible_recipes(self):
        job = dict(size=[1920, 1080, 124], profile="fast", seed=31, weights=run.FILES)
        with TemporaryDirectory() as tmp:
            def candidate(config=job, version="a", enc="text", images="images"):
                return run.first_candidate(Path(tmp), config, {"version": version},
                                           {"encode": enc, "keyframes": images})
            first = candidate()
            self.assertTrue(first["key"])
            self.assertEqual(first, candidate(dict(job, profile="standard", crf=13)))
            for profile in ("detail", "base"):
                self.assertEqual(candidate(dict(job, profile=profile)), {})
            for other in (candidate(dict(job, seed=32)), candidate(enc="other"), candidate(images="other"),
                          candidate(dict(job, size=[1080, 1920, 124])), candidate(version="b")):
                self.assertNotEqual(first, other)
            self.assertFalse(run.first_candidate(None, job, {}, {}))

    def test_layer_progress(self):
        manager = webui.JobManager()
        manager._append_log("Running sample")
        manager._append_log("H3 block 2/4 10/50")
        self.assertEqual(manager.snapshot()["sample_progress"],
                         dict(step=2, total=4, block=10, blocks=50, percent=30))
        manager._append_log("25%|██▌   | 1/4 [00:20]")
        self.assertEqual(manager.snapshot()["sample_progress"]["percent"], 30)
        manager._append_log("H3 block 2/4 15/50")
        self.assertEqual(manager.snapshot()["sample_progress"]["block"], 15)

    def test_interrupted_cli_and_web(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            out = root / "runs" / "test1"
            (root / "comfy_extras").mkdir()
            (root / "comfy_extras/nodes_minimax_h3.py").touch()
            (root / "nodes.py").touch()
            calls = []

            def fake(cmd, **kwargs):
                stage = cmd[3]
                calls.append(stage)
                env = kwargs["env"]
                if stage == "sample" and env["H3_RESUME"] == "0":
                    data, info = step_paths(out, env["H3_STEP_KEY"], 1)
                    data.parent.mkdir()
                    data.write_bytes(b"checkpoint")
                    write_json(info, {"step": 1})
                    raise InterruptedError()
                (out / run.ARTIFACTS[run.STAGES.index(stage)]).write_bytes(stage.encode())
            common = ["run.py", "--comfy", tmp, "--no-cache"]
            start = common + ["--out", str(out), "--prompt", "缓慢推近", "--profile", "detail"]
            recover = common + ["--recover-run", str(out)]
            with patch("run.subprocess.run", side_effect=fake), patch("run.check_models"), \
                    patch("run.video_check"), patch("run.gpu_slot", return_value=nullcontext()):
                with patch("sys.argv", start), self.assertRaises(InterruptedError):
                    run.main()
                self.assertEqual(calls, ["encode", "sample"])
                stale = webui.interrupted_runs(out.parent)[0]
                self.assertEqual((stale["name"], stale["saved"], stale["total"]), ("test1", 1, 6))
                req = {"recover_run": "test1"}
                opts, path = webui.resolve_export(out.parent, req)
                self.assertEqual(opts["profile"], "detail")
                self.assertEqual(path, out.resolve())
                with self.assertRaises(ValueError):
                    webui.resolve_export(out.parent, dict(req, upscale=True))
                cfg = json.loads((out / "job.json").read_text(encoding="utf8"))
                write_json(out / "job.json", dict(cfg, seed=56))
                with self.assertRaises(ValueError):
                    run.recovery_source(out)
                write_json(out / "job.json", cfg)
                (out / "conditioning.pt").write_bytes(b"wrong input")
                with self.assertRaises(ValueError):
                    run.recovery_source(out)
                (out / "conditioning.pt").write_bytes(b"encode")
                with patch("sys.argv", recover):
                    run.main()
                self.assertEqual(calls, ["encode", "sample", "sample", "decode"])
                self.assertEqual(webui.interrupted_runs(out.parent), [])
                self.assertFalse((out / ".h3-steps").exists())
                with self.assertRaises(ValueError):
                    webui.resolve_export(out.parent, req)


@unittest.skipIf(torch is None, "Optional tensor tests run in the local ComfyUI environment")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.key = "f" * 64

    def _evaluate(self, *, resume=False, key=None, fail=0, input_delta=0, pause_after=0):
        state = StepState(self.out, key or self.key, 4, resume, pause_after)
        invoked = []

        def sample_res_multistep(model, x):
            previous = 0
            for i in range(1, 5):
                # Synthetic deterministic two-step recurrence. Require the sampler
                # to rebuild its own state instead of treating the last x as noise.
                prediction = model(x, torch.tensor([i], dtype=torch.float32))
                x = x + previous * 0.1 - prediction * 0.2
                previous = prediction
            return x

        def model(x, sigma):
            i = int(sigma.item())
            if fail == i:
                raise InterruptedError()
            invoked.append(i)
            carry = state.sparse[0][0] if 0 in state.sparse else torch.zeros_like(x)
            state.sparse[0] = (x.clone(), x.clone())
            return x * sigma + carry * 0.7

        sampler = SimpleNamespace(sampler_function=sample_res_multistep)
        state.install(sampler, [SimpleNamespace(register_forward_hook=lambda f: None)])
        x = torch.arange(12, dtype=torch.float32).view(3, 4) + input_delta
        with redirect_stdout(io.StringIO()):
            output = sampler.sampler_function(model, x)
        return output, invoked, state

    def test_replay_outputs_and_sparse_history(self):
        expected, _, _ = self._evaluate(key="a" * 64)
        with self.assertRaises(InterruptedError):
            self._evaluate(fail=3)
        actual, calls, state = self._evaluate(resume=True)
        self.assertEqual(calls, [3, 4])
        self.assertEqual(state.reused, 2)
        self.assertTrue(torch.equal(expected, actual))
        release_steps(self.out, self.key, 4)
        self.assertFalse(step_paths(self.out, self.key, 2)[0].exists())
        self.assertTrue(step_paths(self.out, "a" * 64, 2)[0].exists())

    def test_invalid_step_terminates_replay(self):
        expected, _, _ = self._evaluate()
        data, _ = step_paths(self.out, self.key, 3)
        data.write_bytes(b"incomplete")
        actual, calls, _ = self._evaluate(resume=True)
        self.assertEqual(calls, [3, 4])
        self.assertTrue(torch.equal(expected, actual))
        _, calls, _ = self._evaluate(resume=True, input_delta=1)
        self.assertEqual(calls, [1, 2, 3, 4])

    def test_pause_only_after_a_complete_save(self):
        expected, _, _ = self._evaluate(key="b" * 64)
        with self.assertRaises(SystemExit) as stop:
            self._evaluate(pause_after=2)
        self.assertEqual(stop.exception.code, PAUSED)
        self.assertTrue(all(p.is_file() for p in step_paths(self.out, self.key, 2)))
        self.assertFalse(any(p.is_file() for p in step_paths(self.out, self.key, 3)))
        marker = self.out / PAUSE_REQUEST
        marker.touch()
        with self.assertRaises(SystemExit):
            self._evaluate(resume=True)
        marker.unlink()
        resumed, calls, _ = self._evaluate(resume=True)
        self.assertEqual(calls, [4])
        self.assertTrue(torch.equal(expected, resumed))
        with patch.object(StepState, "_store", side_effect=OSError("full")):
            result, calls, _ = self._evaluate(pause_after=2)
        self.assertEqual(calls, [1, 2, 3, 4])
        self.assertTrue(torch.equal(expected, result))

    def test_cross_profile_reuse_requires_matching_tensors_and_full_attention(self):
        cache = self.out / "cache"
        cfg = dict(size=[1344, 768, 39], profile="fast", seed=31, weights=run.FILES)
        args = ({}, {"encode": "test"})
        first = run.first_candidate(cache, cfg, *args)
        x, sigma = torch.arange(16, dtype=torch.float32), torch.tensor([1.0])
        calls = []

        def model(x, s):
            calls.append("call")
            return x + s

        def evaluate(key, source, x=x, sigma=sigma, threshold=None, calls_so_far=0):
            state = StepState(self.out, key*64, 4, first=source)
            state.sparse_start = threshold
            state.sparse_calls = calls_so_far
            with redirect_stdout(io.StringIO()):
                result = state.evaluate(model, x, sigma)
            self.assertTrue(torch.equal(result, x+sigma))
            return state

        self.assertFalse(evaluate("a", first, calls_so_far=1).shared_first)
        run.remember_first(cache, self.out, "a"*64, first)
        self.assertEqual(run.first_candidate(cache, cfg, *args), first)
        self.assertFalse(evaluate("b", first).shared_first)
        run.remember_first(cache, self.out, "b"*64, first)
        found = run.first_candidate(cache, dict(cfg, profile="standard"), *args)
        self.assertIn("path", found)
        state = evaluate("c", found, threshold=0.8)
        self.assertTrue(state.metrics()["shared_first"])
        self.assertEqual(len(calls), 2)
        # Later steps always run the model from the requested profile.
        state.evaluate(model, x, sigma)
        self.assertEqual(len(calls), 3)
        # A restart can use the ordinary private checkpoint after the shared file expires.
        recovered = StepState(self.out, "c"*64, 4, resume=True)
        with redirect_stdout(io.StringIO()):
            recovered.evaluate(model, x, sigma)
        self.assertEqual(recovered.reused, 1)
        self.assertFalse(evaluate("d", found, x=x+1).shared_first)
        self.assertFalse(evaluate("e", found, sigma=sigma*0.5).shared_first)
        self.assertFalse(evaluate("f", found, threshold=1.0).shared_first)
        self.assertFalse(evaluate("1", dict(found, key="different")).shared_first)
        Path(found["path"]).write_bytes(b"truncated")
        self.assertFalse(evaluate("2", found).shared_first)
        self.assertNotIn("path", run.first_candidate(cache, cfg, *args))
