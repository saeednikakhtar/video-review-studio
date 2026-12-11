"""Play two full recordings and check the library, upload, and webcam in Chromium."""

import argparse
from pathlib import Path
from time import perf_counter

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8877")
    parser.add_argument("--library-clip", default="Close quadcopter against the sky",
                        help="Title of a library video containing a visible drone")
    parser.add_argument("--upload", type=Path, required=True, help="Short video containing a visible drone")
    parser.add_argument("--camera", type=Path, required=True, help="Y4M input containing a visible drone")
    parser.add_argument("--chromium", type=Path, help="Use an existing Chromium-based browser")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=args.chromium,
            args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                  f"--use-file-for-fake-video-capture={args.camera.resolve()}"],
        )
        context = browser.new_context(permissions=["camera"], viewport={"width": 1280, "height": 850})
        context.add_init_script("""(() => {
            window.observedLabels = new Set();
            const fillText = CanvasRenderingContext2D.prototype.fillText;
            CanvasRenderingContext2D.prototype.fillText = function(label, ...args) {
                if (this.canvas.id === 'live-output') window.observedLabels.add(label.split(' ')[0]);
                return fillText.call(this, label, ...args);
            };
        })()""")
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        player = page.locator("#live-player")

        def detector_replied(response):
            return (response.url == f"{url}/api/live" and response.ok and response.request.method == "POST"
                    and response.request.headers.get("x-objects") == "both")

        def confirm_overlay(label):
            page.wait_for_function("(label) => window.observedLabels.has(label)", arg=label, timeout=16000)
            expect(page.locator("#live-error")).to_be_hidden()
            assert not errors, errors

        page.goto(url, wait_until="networkidle")
        expect(page.get_by_role("heading", name="Assignment review")).to_be_visible()
        page.wait_for_function("async () => (await (await fetch('/api/live')).json()).ready", timeout=25000)

        player.focus()
        page.keyboard.press("Space")
        page.wait_for_function("() => document.querySelector('#live-player').currentTime >= 7.5", timeout=20000)
        confirm_overlay("Drone")
        player.evaluate("(v) => v.pause()")
        page.evaluate("window.observedLabels.clear()")
        player.evaluate("(v) => { v.currentTime = 6.9; }")
        page.wait_for_function("""() => {
            const v = document.querySelector('#live-player');
            const overlay = document.querySelector('#live-output');
            return v.paused && !v.seeking && Math.abs(Number(overlay.dataset.overlayTime) - 6.9) < 0.05;
        }""", timeout=18000)
        confirm_overlay("Drone")
        print("Native Play and paused seek: drone drawn on the expected displayed frame", flush=True)

        page.reload(wait_until="networkidle")
        for clip in ("VideoTest01", "VideoTest02"):
            page.evaluate("window.observedLabels.clear()")
            with page.expect_response(
                lambda response: response.url == f"{url}/api/file-window" and response.ok
                and response.request.post_data_json.get("clip") == clip, timeout=20000,
            ):
                page.locator(f'[data-clip="{clip}"]').click()
            page.wait_for_function("() => !document.querySelector('#live-player').paused")
            started = perf_counter()
            remaining = player.evaluate("(v) => v.duration - v.currentTime")
            page.wait_for_function("() => document.querySelector('#live-player').ended", timeout=55000)
            elapsed = perf_counter() - started
            assert elapsed <= remaining + 5, (clip, elapsed, remaining)
            expect(player).to_have_js_property("playbackRate", 1)
            confirm_overlay("Drone")
            confirm_overlay("Car")
            print(f"{clip}: full 1x playback, Drone and Car labels, {elapsed:.1f}s for {remaining:.1f}s remaining", flush=True)

        page.goto(f"{url}/tests", wait_until="networkidle")
        with page.expect_response(detector_replied, timeout=20000):
            page.get_by_role("button", name=args.library_clip).click()
        confirm_overlay("Drone")
        print("Library: selected clip autoplays and draws detections", flush=True)

        player.evaluate("(v) => v.pause()")
        page.evaluate("window.observedLabels.clear()")
        page.locator("#live-file").set_input_files(args.upload)
        page.wait_for_function("""() => {
            const v = document.querySelector('#live-player');
            return v.currentSrc.startsWith('blob:') && !v.paused && v.currentTime > 0;
        }""", timeout=20000)
        confirm_overlay("Drone")
        print("Upload: plays and detects on the video", flush=True)

        page.goto(f"{url}/live", wait_until="networkidle")
        with page.expect_response(detector_replied, timeout=20000):
            page.get_by_role("button", name="Start webcam").click()
        confirm_overlay("Drone")
        player.evaluate("(v) => { window.cameraTrack = v.srcObject.getVideoTracks()[0] }")
        page.get_by_role("button", name="Stop webcam").click()
        expect(player).to_be_hidden()
        assert page.evaluate("window.cameraTrack.readyState") == "ended"
        print("Webcam: detects from simulated camera and releases the camera on stop", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
