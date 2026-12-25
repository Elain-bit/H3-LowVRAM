import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run


class PipelineTests(unittest.TestCase):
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

            argv = ["run.py", "--comfy", tmp, "--out", str(out)]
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


if __name__ == "__main__":
    unittest.main()
