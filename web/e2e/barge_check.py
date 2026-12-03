#!/usr/bin/env python3
"""Browser barge-in check: an interrupting sentence must be heard from its
first syllable.

Runs the real page in Chromium with a fake microphone that plays barge.wav —
the first question, a pause, then the interrupting question. When the second
question starts the assistant is still speaking, so the page has to detect a
barge-in, replay its lead-in and let the recognizer transcribe the whole
sentence. The regression this guards against reported "干什么的？" instead of
"巴菲特家族是干什么的？", because the page cleared its pre-roll on the first
quiet frame.

Requires a voice-server that can actually transcribe (vendor credentials) and
Playwright (`pip install playwright && playwright install chromium`):

    python3 web/e2e/barge_check.py --url http://127.0.0.1:8090

With a started server the page is served by it, so the URL is the server's.
Pass --key (or VOICE_API_KEY) for a server that requires one.
"""

import argparse
import os
import sys
import time

from playwright.sync_api import sync_playwright

# The interrupting question in barge.wav. The transcript must contain it
# verbatim: the bug this checks ate the first one or two characters.
EXPECTED = "巴菲特家族是干什么的？"


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=os.environ.get("VOICE_URL", "http://127.0.0.1:8090"),
                    help="voice-server base URL (serves the page)")
    ap.add_argument("--key", default=os.environ.get("VOICE_API_KEY", ""),
                    help="API key, if the server requires one")
    ap.add_argument("--wav", default=os.path.join(here, "barge.wav"),
                    help="fake microphone capture")
    ap.add_argument("--seconds", type=float, default=26.0,
                    help="how long to run the call")
    args = ap.parse_args()

    url = args.url.rstrip("/") + "/?debug=1"
    if args.key:
        url += "&key=" + args.key

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=[
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            "--use-file-for-fake-audio-capture=" + os.path.abspath(args.wav),
            "--autoplay-policy=no-user-gesture-required",
        ])
        ctx = browser.new_context(permissions=["microphone"])
        page = ctx.new_page()
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(url, wait_until="load", timeout=25000)
        # The call button only appears once the page knows it may use the mic.
        page.wait_for_function("document.getElementById('gate').hidden === true", timeout=15000)
        page.click("#call")

        dbg = ""
        deadline = time.time() + args.seconds
        while time.time() < deadline:
            try:
                dbg = page.evaluate(
                    "() => { const pres = document.querySelectorAll('pre');"
                    " return pres.length ? pres[pres.length-1].textContent : ''; }")
            except Exception:
                pass
            time.sleep(0.25)

        users = page.eval_on_selector_all(".msg.user", "els => els.map(e => e.textContent)")
        browser.close()

    print("=== user transcript ===")
    for u in users:
        print(repr(u))
    print("=== turn opens ===")
    for line in dbg.splitlines():
        if "turn open" in line:
            print(line)
    if errors:
        print("console errors:", errors[:3])

    # The transcript alone is not enough: a run where the reply had already
    # stopped would transcribe the question without ever exercising a barge-in.
    if not any("turn open (barge-in)" in line for line in dbg.splitlines()):
        print("FAIL: the page never treated the interruption as a barge-in", file=sys.stderr)
        return 1
    if not any(EXPECTED in u for u in users):
        print(f"FAIL: no transcript contains {EXPECTED!r}", file=sys.stderr)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
