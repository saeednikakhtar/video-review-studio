"""Loopback server for the live video and webcam workspace."""

import argparse
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import secrets
import sys
from threading import Lock, Thread
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener
import webbrowser

from . import LOCAL_DATA, MODEL_DIR, PROJECT_ROOT, SAMPLES_DIR
from .recording_review import RecordingReview, cached_copy

WEB_ASSETS = {
    "/": "assignments.html",
    "/assignments/preview": "assignments.html",
    "/tests": "test-videos.html",
    "/live": "camera.html",
    **{f"/{name}": name for name in (
        "file-playback.js", "test-library.js", "live.js", "live-flow.js", "vendor/jsfeat.min.js",
        "styles.css", "live.css", "favicon.svg",
    )},
}
SAMPLE_ASSETS = {
    "/clips/VideoTest01.mp4": "VideoTest01.mp4",
    "/clips/VideoTest02.mp4": "VideoTest02.mp4",
    "/clips/VideoTest01.jpg": "live/VideoTest01.jpg",
    "/clips/VideoTest02.jpg": "live/VideoTest02.jpg",
    "/clips/rural.mp4": "live/rural.mp4",
    "/library/index.json": "library/index.json",
}
OBJECTS = {"both": ("Drone", "Car"), "drone": ("Drone",), "car": ("Car",)}
MAX_FRAME = 1024**2
DEFAULT_PORT = 8877


class LiveServer(ThreadingHTTPServer):
    def __init__(self, address, samples_dir=SAMPLES_DIR, *, model_dir=MODEL_DIR,
                 pixel_cache_dir=None, media_cache_dir=None):
        super().__init__(address, Handler)
        self.samples_dir = samples_dir
        self.model_dir = model_dir
        self.media_cache = media_cache_dir
        self.media_proxies = self.load_media_proxies()
        self.assets = {url: PROJECT_ROOT / "web" / filename for url, filename in WEB_ASSETS.items()}
        self.assets.update({url: samples_dir / filename for url, filename in SAMPLE_ASSETS.items()})
        library = samples_dir / "library"
        for poster in (library / "posters").glob("*.jpg"):
            self.assets["/library/posters/" + poster.name] = poster
        for clip in library.glob("*"):
            if clip.is_file() and re.fullmatch(r"[a-z0-9-]+\.(?:mp4|webm)", clip.name):
                self.assets[f"/library/{clip.name}"] = clip
        self.token = secrets.token_urlsafe(24)
        self.detector_lock = Lock()
        self.detector = None
        self.warmup_lock = Lock()
        self.warming = False
        self.recordings = RecordingReview(self.measure_file_frame,self.measure_file_pair,self.verify_bank_crop,
                                          samples_dir=samples_dir,pixel_cache_dir=pixel_cache_dir,
                                          prepare_view=self.prepare_recording_view)

    def prepare_recording_view(self, image, vehicle_frame, vehicle_restore):
        with self.detector_lock:
            return self.get_detector().prepare_source_view(image,vehicle_frame,vehicle_restore)

    def load_media_proxies(self):
        if self.media_cache is not None:
            try:
                document = json.loads((self.media_cache / "proxies.json").read_bytes())
                return document if isinstance(document,dict) else {}
            except (OSError,ValueError):
                pass
        return {}

    def browser_media(self, source):
        relative = source.relative_to(self.samples_dir)
        proxy_stamp = self.media_proxies.get(relative.as_posix())
        if proxy_stamp is not None:
            proxy = self.media_cache / "proxies" / relative.with_suffix(".mp4")
            stamp = source.stat()
            if proxy_stamp == [stamp.st_size,stamp.st_mtime_ns] and proxy.is_file():
                return proxy
        return cached_copy(source,self.media_cache / relative.parent)

    def measure_file_frame(self, *args, **kwargs):
        with self.detector_lock:
            return self.get_detector().measure(*args,**kwargs)

    def measure_file_pair(self, *args, **kwargs):
        with self.detector_lock:
            return self.get_detector().measure_pair(*args,**kwargs)

    def verify_bank_crop(self, *args, **kwargs):
        with self.detector_lock:
            return self.get_detector().verify_bank_crop(*args,**kwargs)

    def get_detector(self):
        if self.detector is None:
            prepare_accelerator()
            from .live_detection import LiveDetector
            from . import file_tracker
            detector = LiveDetector(model_dir=self.model_dir)
            detector.warmup()
            self.detector = detector
        return self.detector

    def prewarm(self):
        with self.warmup_lock:
            if self.detector is not None or self.warming:
                return
            self.warming = True

        def load():
            try:
                with self.detector_lock:
                    self.get_detector()
            except Exception as error:
                print(f"Live model preloading failed: {error}", flush=True)
            finally:
                with self.warmup_lock:
                    self.warming = False

        Thread(target=load, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(45)

    def log_message(self, fmt, *args):
        if len(args) > 1 and str(args[1]).startswith("5"):
            super().log_message(fmt, *args)

    def trusted_host(self):
        return self.headers.get("Host", "").lower() in {
            f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}",
        }

    def headers_common(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; "
                         "media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")

    def reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.headers_common()
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def serve_asset(self, path):
        if (self.server.media_cache is not None and path.suffix in {".mp4", ".webm"} and
                path.is_relative_to(self.server.samples_dir)):
            path = self.server.browser_media(path)
        size = path.stat().st_size
        start, end = 0, size - 1
        byte_range = self.headers.get("Range")
        if byte_range:
            match = re.fullmatch(r"bytes=(\d{0,16})-(\d{0,16})", byte_range)
            if match:
                first, last = match.groups()
                if first:
                    start, end = int(first), min(end, int(last)) if last else end
                elif last:
                    start = max(0, size - int(last))
            if not match or not any(match.groups()) or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        length = max(0, end - start + 1)
        self.send_response(206 if byte_range else 200)
        self.headers_common()
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "private, max-age=3600" if path.suffix in {".mp4", ".webm"} else "no-cache")
        self.send_header("Accept-Ranges", "bytes")
        if byte_range:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command != "HEAD":
            with path.open("rb") as stream:
                stream.seek(start)
                while length:
                    chunk = stream.read(min(length, 512 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    length -= len(chunk)

    def do_GET(self):
        try:
            path = urlsplit(self.path).path
            if not self.trusted_host():
                self.reply({"error": "Use the local dashboard address."}, 403)
            elif path == "/api/live":
                if urlsplit(self.path).query in {"warmup=1","warmup=file"}:
                    self.server.prewarm()
                self.reply({"token": self.server.token, "mode": "live", "build": "shared-engine-local",
                            "ready": self.server.detector is not None})
            elif (asset := self.server.assets.get(path)) is not None and asset.is_file():
                self.serve_asset(asset)
            else:
                self.reply({"error": "Page not found."}, 404)
        except (ConnectionError, TimeoutError):
            pass

    do_HEAD = do_GET

    def do_POST(self):
        try:
            origin = self.headers.get("Origin")
            if (not self.trusted_host() or self.headers.get("X-Review-Token") != self.server.token or
                    origin and origin != "http://" + self.headers["Host"]):
                self.reply({"error": "Refresh the local dashboard and try again."}, 403)
                return
            path = urlsplit(self.path).path
            if path == "/api/file-window":
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 1024 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Send a valid local recording request.")
                data = json.loads(self.rfile.read(size))
                if self.server.detector is None and isinstance(data, dict) and data.get("clip"):
                    with self.server.detector_lock:
                        self.server.get_detector()
                self.reply(self.server.recordings.request(data))
                return
            if path != "/api/live":
                self.reply({"error": "Action not found."}, 404)
                return
            self.inspect_frame()
        except (ConnectionError, TimeoutError):
            pass
        except ValueError as error:
            self.reply({"error": str(error)}, 400)
        except Exception as error:
            print(f"Live frame failed: {error}", flush=True)
            self.reply({"error": "Live detection failed. See the local dashboard log."}, 500)

    def inspect_frame(self):
        size = int(self.headers.get("Content-Length", 0))
        mode = self.headers.get("X-Objects", "both")
        if not 0 < size <= MAX_FRAME or self.headers.get("Transfer-Encoding"):
            raise ValueError("The frame is empty or exceeds 1 MB.")
        if mode not in OBJECTS or self.headers.get_content_type() != "image/jpeg":
            raise ValueError("Choose a supported object class and send a JPEG frame.")
        vicinity = None
        hint = self.headers.get("X-Drone-Region", "")
        if hint and "Drone" in OBJECTS[mode]:
            if not re.fullmatch(r"(?:0|1)(?:\.\d{1,4})?(?:,(?:0|1)(?:\.\d{1,4})?){2}", hint):
                raise ValueError("The drone search region is invalid.")
            vicinity = tuple(map(float, hint.split(",")))
            if not all(0 <= value <= 1 for value in vicinity) or not .008 <= vicinity[2] <= .42:
                raise ValueError("The drone search region is outside the frame.")
        data = self.rfile.read(size)
        if len(data) != size or not data.startswith(b"\xff\xd8"):
            raise ValueError("The JPEG frame is incomplete.")
        if not self.server.detector_lock.acquire(blocking=False):
            self.reply({"error": "The detector is finishing another frame."}, 429)
            return
        try:
            quick = mode == "both" and self.headers.get("X-Sampling-Pass") == "quick"
            result = self.server.get_detector().inspect(data, OBJECTS[mode], vicinity=vicinity, quick=quick)
        finally:
            self.server.detector_lock.release()
        self.reply(result)


def panel_address(port=DEFAULT_PORT):
    """Keep the original address unless an older running panel already owns it."""
    client=build_opener(ProxyHandler({}))
    address=f"http://127.0.0.1:{port}/"
    try:
        with client.open(address+"api/live",timeout=1) as response:
            if json.load(response).get("mode") != "live":
                return address,False
    except (OSError,ValueError):
        return address,False
    try:
        with client.open(address+"file-playback.js",timeout=1) as response:
            if response.status==200:
                return address,True
    except OSError:
        pass
    if port==8791:
        return panel_address(8795)
    return address,False


class DashboardAlias(BaseHTTPRequestHandler):
    """Keep earlier dashboard links usable without loading another detector."""

    def do_GET(self):
        path = urlsplit(self.path).path
        page = path if path in {"/live", "/tests"} else "/"
        self.send_response(302)
        self.send_header("Location", f"http://127.0.0.1:{self.server.dashboard_port}{page}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_HEAD = do_GET

    def log_message(self, fmt, *args):
        pass


def prepare_accelerator():
    # Keep the optional Windows driver runtime local to the dashboard process.
    # Load it with the detector after the panel is already listening.
    accelerator = LOCAL_DATA / "vehicle-gpu"
    if sys.platform == "win32" and (accelerator / "onnxruntime/capi/DirectML.dll").is_file():
        sys.path.insert(0,str(accelerator))
        try:
            import onnxruntime
        except (ImportError, OSError):
            sys.path.remove(str(accelerator))
            for name in tuple(sys.modules):
                if name == "onnxruntime" or name.startswith("onnxruntime."):
                    sys.modules.pop(name,None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR,
                        help="Directory holding the original recordings and playback files")
    parser.add_argument("--models-dir", type=Path, default=MODEL_DIR,
                        help="Directory holding the ONNX models and prompt arrays")
    parser.add_argument("--pixel-cache-dir", type=Path, default=LOCAL_DATA / "pixel-cache",
                        help="Optional local copies of the source pixel indexes")
    parser.add_argument("--media-cache-dir", type=Path, default=LOCAL_DATA / "media-cache",
                        help="Optional local copies of the browser source videos")
    parser.add_argument("--alias", type=int, action="append", default=[], help="Redirect an earlier local port")
    parser.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")
    parser.add_argument("--no-open", dest="open", action="store_false")
    args = parser.parse_args()
    if args.open:
        address, running = panel_address(args.port)
        if running:
            webbrowser.open(address)
            return
        args.port = urlsplit(address).port
    pixel_cache = args.pixel_cache_dir if args.pixel_cache_dir.is_dir() else None
    media_cache = args.media_cache_dir if args.media_cache_dir.is_dir() else None
    with ExitStack() as servers:
        server = servers.enter_context(LiveServer(("127.0.0.1", args.port), args.samples_dir.resolve(),
                                                 model_dir=args.models_dir.resolve(),
                                                 pixel_cache_dir=pixel_cache, media_cache_dir=media_cache))
        for port in dict.fromkeys(args.alias):
            if port == args.port:
                continue
            try:
                alias = servers.enter_context(ThreadingHTTPServer(("127.0.0.1", port), DashboardAlias))
            except OSError:
                print(f"Earlier dashboard port {port} is already in use.", flush=True)
                continue
            alias.dashboard_port = args.port
            Thread(target=alias.serve_forever, daemon=True).start()
            servers.callback(alias.shutdown)
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"Video Review Studio is ready at {address}", flush=True)
        server.prewarm()
        if args.open:
            Thread(target=webbrowser.open, args=(address,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
