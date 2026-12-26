import base64
import http.client
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from PIL import Image

import webui


def make_png_data_url(color=(10, 20, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class WebUITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()
        sample_run = self.runs / "demo_run"
        sample_run.mkdir()
        (sample_run / "video.mp4").write_bytes(b"0123456789abcdef")
        (sample_run / "job.json").write_text(json.dumps({
            "prompt": "test leaf",
            "size": [512, 288, 39],
            "seed": 31,
            "images": ["abc"],
            "encode_device": "gpu",
        }), encoding="utf8")
        (sample_run / "encode.json").write_text(json.dumps({"seconds": 31.2, "cached": False}), encoding="utf8")

        self.manager = webui.JobManager(comfy="", models="", runs_dir=self.runs)
        self.port = webui.pick_port(0)
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), webui.make_handler(self.manager))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = dict(headers or {})
            if body is not None and "Content-Type" not in hdrs:
                hdrs["Content-Type"] = "application/json"
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, resp.getheaders(), resp.read()
        finally:
            conn.close()

    def test_index_status_and_history(self):
        status, _, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("H3-LowVRAM", body.decode("utf8"))

        status, _, body = self.request("GET", "/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "idle")

        status, _, body = self.request("GET", "/api/history")
        self.assertEqual(status, 200)
        hist = json.loads(body)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["name"], "demo_run")
        self.assertEqual(hist[0]["mode"], "单首图")
        self.assertEqual(hist[0]["seconds"], 31.2)

    def test_pause_requires_current_sampling_job(self):
        folder = self.runs / "resumable"
        folder.mkdir()
        (folder / "recovery.json").write_text("{}")
        marker = folder / webui.h3_run.PAUSE_REQUEST
        self.manager.state.update(status="running", run_name="resumable", stage="encode")
        self.assertEqual(self.request("POST", "/api/pause/resumable")[0], 409)
        self.manager._append_log("Running sample")
        self.assertEqual(self.request("POST", "/api/pause/other")[0], 409)
        self.assertFalse(marker.exists())
        self.assertEqual(self.request("POST", "/api/pause/resumable")[0], 200)
        self.assertTrue(marker.is_file())
        self.assertTrue(self.manager.snapshot()["pause_pending"])
        self.assertEqual(self.request("POST", "/api/pause/resumable")[0], 409)

    def test_video_range_and_traversal_block(self):
        status, _, body = self.request("GET", "/api/video/demo_run", headers={"Range": "bytes=2-5"})
        self.assertEqual(status, 206)
        self.assertEqual(body, b"2345")

        status, _, _ = self.request("GET", "/api/video/..%2Fsecret")
        self.assertEqual(status, 400)

    def test_origin_and_host_security(self):
        status, _, _ = self.request("POST", "/api/cancel", headers={"Origin": "https://evil.example"})
        self.assertEqual(status, 403)

        status, _, _ = self.request("GET", "/api/status", headers={"Host": "evil.example:7860"})
        self.assertEqual(status, 403)

    def test_decode_data_url_and_log_parser(self):
        out_img = webui.decode_data_url(make_png_data_url(), self.root / "img")
        self.assertTrue(out_img.is_file())
        self.assertEqual(out_img.suffix, ".png")
        with self.assertRaises(ValueError):
            webui.decode_data_url("data:image/png;base64,notvalidbase64!!!", self.root / "bad")

        self.manager._append_log("Running sample")
        self.manager._append_log(" 50%|█████     | 2/4 [03:46<03:45, 112.94s/it]")
        self.manager._append_log("Cache hit encode {'seconds': 0.02, 'sha256': 'abc', 'cached': True}")
        snap = self.manager.snapshot()
        self.assertEqual(snap["stage"], "sample")
        self.assertEqual(snap["sample_progress"], {"percent": 50, "step": 2, "total": 4})
        self.assertTrue(snap["completed_stages"]["encode"]["cached"])

    def test_start_validation_and_single_job_lock(self):
        with patch("webui.validate_paths", return_value=(self.root, self.root)):
            status, _, body = self.request("POST", "/api/start", body=json.dumps({
                "comfy": str(self.root), "models": str(self.root),
                "width": 33, "height": 32, "frames": 5, "seed": 31,
            }))
            self.assertEqual(status, 400)
            self.assertFalse(json.loads(body)["ok"])

            status, _, body = self.request("POST", "/api/start", body=json.dumps({
                "comfy": str(self.root), "models": str(self.root),
                "width": 320, "height": 192, "frames": 5, "seed": 31,
                "last_frame": make_png_data_url(),
            }))
            self.assertEqual(status, 400)
            self.assertIn("首帧", json.loads(body)["error"])


if __name__ == "__main__":
    unittest.main()
