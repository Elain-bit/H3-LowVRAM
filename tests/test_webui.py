import base64
import http.client
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import shutil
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

    def test_compare_only_plays_two_local_history_items(self):
        other = self.runs / "take_02"
        other.mkdir()
        (other / "video.mp4").write_bytes(b"mock clip")
        (other / "job.json").write_text(json.dumps({"profile": "fast", "prompt": "private prompt",
                                                   "size": [512, 288, 39], "seed": 2**64-1,
                                                   "crf": "</script><b>injected</b>"}))
        (other / "sample.json").write_text(json.dumps({"seconds": 125.67, "shared_first": True}))
        status, headers, body = self.request("GET", "/compare?a=take_02&b=demo_run")
        self.assertEqual(status, 200)
        self.assertIn("no-store", dict(headers)["Cache-Control"])
        page = body.decode("utf8")
        self.assertNotIn("test leaf", page)
        self.assertNotIn("private prompt", page)
        self.assertNotIn("<b>injected", page)
        payload = page.split('<script id="data" type="application/json">')[1].split('</script>')[0]
        pair, = json.loads(payload)
        self.assertEqual(pair["a"]["url"], "/api/video/take_02")
        self.assertEqual(pair["b"]["url"], "/api/video/demo_run")
        self.assertEqual(pair["facts"]["A 种子"], str(2**64-1))
        self.assertIn("复用首步", pair["facts"]["A 采样阶段"])
        for query in ("a=demo_run", "a=demo_run&b=demo_run", "a=..%2Fprivate&b=demo_run",
                      "a=a&b=b&c=c", "a=.cache&b=demo_run"):
            self.assertEqual(self.request("GET", "/compare?" + query)[0], 400)
        self.assertEqual(self.request("GET", "/compare?a=demo_run&b=no_such_run")[0], 404)

    def test_video_range_suffixes_and_past_the_end(self):
        for spec, expected in [("-4", b"cdef"), ("12-", b"cdef"), ("12-100", b"cdef"),
                               ("-24", b"0123456789abcdef")]:
            status, headers, result = self.request("GET", "/api/video/demo_run", headers={"Range": "bytes=" + spec})
            self.assertEqual((status, result), (206, expected))
            self.assertEqual(dict(headers)["Content-Range"], f"bytes {16-len(expected)}-15/16")
        for spec in ("-0", "16-", "20-25", "6-3"):
            status, headers, result = self.request("GET", "/api/video/demo_run", headers={"Range": "bytes=" + spec})
            self.assertEqual((status, result), (416, b""))
            self.assertEqual(dict(headers)["Content-Range"], "bytes */16")
        status, _, result = self.request("GET", "/api/video/demo_run", headers={"Range":"bytes=0-1,10-11"})
        self.assertEqual((status, result), (200, b"0123456789abcdef"))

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

    def test_local_example_and_read_only_middle_frame(self):
        status, _, body = self.request("GET", "/api/example", headers={"Range": "bytes=0-7"})
        self.assertEqual(status, 206)
        self.assertEqual(body, webui.EXAMPLE.read_bytes()[:8])
        folder = self.runs / "leaf"
        folder.mkdir()
        shutil.copyfile(webui.EXAMPLE, folder / "video.mp4")
        (folder / "job.json").write_text(json.dumps({"size": [1344,768,124]}))
        for url, width in (("/api/example.jpg", 960), ("/api/thumbnail/leaf", 384)):
            status, headers, data = self.request("GET", url)
            self.assertEqual(status, 200)
            self.assertEqual(dict(headers)["Content-Type"], "image/jpeg")
            with Image.open(io.BytesIO(data)) as picture:
                self.assertLessEqual(picture.width, width)
                self.assertGreater(picture.width, width // 2)
                picture.verify()
            with patch("webui.subprocess.check_output", side_effect=AssertionError("cache miss")):
                self.assertEqual(self.request("GET", url)[2], data)
        self.assertEqual(set(p.name for p in folder.iterdir()), {"job.json", "video.mp4"})
        self.assertEqual(self.request("GET", "/api/thumbnail/..%2Fleaf")[0], 400)
        self.assertEqual(self.request("GET", "/api/thumbnail/.ui_uploads")[0], 400)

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
