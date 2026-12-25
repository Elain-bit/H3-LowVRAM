import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import mcp_server


class FakeProc:
    def __init__(self, out_dir, lines, rc=0):
        self.pid = 999999
        self.stdout = io.StringIO("\n".join(lines) + "\n")
        self._out_dir = out_dir
        self._rc = rc

    def wait(self):
        if self._rc == 0:
            self._out_dir.mkdir(parents=True, exist_ok=True)
            (self._out_dir / "video.mp4").write_bytes(b"mp4bytes")
        return self._rc

    def terminate(self):
        pass


class MCPServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()
        demo = self.runs / "clip1"
        demo.mkdir()
        (demo / "video.mp4").write_bytes(b"0123456789")
        (demo / "job.json").write_text(json.dumps({
            "prompt": "pond leaf",
            "size": [1344, 768, 124],
            "seed": 31,
            "images": ["h1"],
        }), encoding="utf8")
        self.runner = mcp_server.MCPJobRunner(comfy=str(self.root), models=str(self.root), runs_dir=self.runs)
        self.server = mcp_server.MCPServer(self.runner)

    def tearDown(self):
        self.tmp.cleanup()

    def test_stdio_newline_handshake_and_tools_list(self):
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "h3_list_videos", "arguments": {"limit": 5}}},
        ]
        in_buf = io.BytesIO(("\n".join(json.dumps(r) for r in reqs) + "\n").encode("utf8"))
        out_buf = io.BytesIO()
        mcp_server.serve_stdio(self.server, stdin=in_buf, stdout=out_buf)
        resps = [json.loads(line) for line in out_buf.getvalue().decode("utf8").splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in resps], [1, 2, 3, 4])
        self.assertEqual(resps[0]["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(resps[0]["result"]["serverInfo"]["name"], "h3-lowvram")
        tool_names = [t["name"] for t in resps[2]["result"]["tools"]]
        self.assertEqual(tool_names, [
            "h3_check_environment",
            "h3_start_generation",
            "h3_job_status",
            "h3_cancel_job",
            "h3_list_videos",
        ])
        listed = json.loads(resps[3]["result"]["content"][0]["text"])
        self.assertEqual(len(listed["videos"]), 1)
        self.assertEqual(listed["videos"][0]["name"], "clip1")
        self.assertTrue(listed["videos"][0]["video_path"].endswith("video.mp4"))

    def test_content_length_framing(self):
        body = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf8")
        in_buf = io.BytesIO(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        out_buf = io.BytesIO()
        mcp_server.serve_stdio(self.server, stdin=in_buf, stdout=out_buf)
        raw = out_buf.getvalue()
        self.assertTrue(raw.startswith(b"Content-Length:"))
        payload = json.loads(raw.split(b"\r\n\r\n", 1)[1].decode("utf8"))
        self.assertEqual(payload["id"], 9)

    def test_validation_and_error_handling(self):
        with patch("webui.validate_paths", return_value=(self.root, self.root)):
            r1 = self.server.handle_message({
                "jsonrpc": "2.0", "id": 10, "method": "tools/call",
                "params": {"name": "h3_start_generation", "arguments": {"width": 33, "height": 32, "frames": 5}},
            })
            self.assertTrue(r1["result"]["isError"])

            img = self.root / "end.png"
            Image.new("RGB", (32, 32), (1, 2, 3)).save(img)
            r2 = self.server.handle_message({
                "jsonrpc": "2.0", "id": 11, "method": "tools/call",
                "params": {"name": "h3_start_generation", "arguments": {"width": 320, "height": 192, "frames": 5, "last_frame": str(img)}},
            })
            self.assertTrue(r2["result"]["isError"])
            self.assertIn("first_frame", r2["result"]["content"][0]["text"])

        r3 = self.server.handle_message({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "nope"}})
        self.assertEqual(r3["error"]["code"], -32602)

    def test_start_generation_mocked_async_completion(self):
        img = self.root / "first.png"
        Image.new("RGB", (64, 32), (10, 20, 30)).save(img)
        lines = [
            "Cache hit encode {'seconds': 0.02, 'sha256': 'aaa', 'cached': True}",
            "Running keyframes",
            "keyframes {'seconds': 14.0, 'sha256': 'bbb'}",
            "Running sample",
            " 50%|█████     | 2/4 [01:00<01:00, 30.00s/it]",
            "sample {'seconds': 120.0, 'sha256': 'ccc'}",
            "Running decode",
            "decode {'seconds': 20.0, 'sha256': 'ddd'}",
        ]

        def fake_popen(cmd, **kwargs):
            out_dir = Path(cmd[cmd.index("--out") + 1])
            return FakeProc(out_dir, lines, rc=0)

        with patch("webui.validate_paths", return_value=(self.root, self.root)), \
                patch("mcp_server.subprocess.Popen", side_effect=fake_popen):
            resp = self.server.handle_message({
                "jsonrpc": "2.0", "id": 20, "method": "tools/call",
                "params": {
                    "name": "h3_start_generation",
                    "arguments": {
                        "prompt": "leaf ripples",
                        "first_frame": str(img),
                        "width": 320, "height": 192, "frames": 5, "seed": 31,
                        "out_name": "unit_mcp_out",
                        "wait_seconds": 5,
                    },
                },
            })
        self.assertFalse(resp["result"]["isError"])
        data = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(data["status"], "done")
        self.assertEqual(data["run_name"], "unit_mcp_out")
        self.assertTrue(data["video_path"].endswith("video.mp4"))
        self.assertTrue(data["completed_stages"]["encode"]["cached"])
        self.assertEqual(data["sample_progress"]["percent"], 50)


if __name__ == "__main__":
    unittest.main()
