"""Render the README demo video (index.html) frame by frame.

  uv run --with playwright python capture.py preview 2.0 6.5 ...   -> preview_<t>.png
  uv run --with playwright python capture.py frames                -> frames/00000.png ...

Then encode (frames/ and w1600/ are not kept in the repo):

  ffmpeg -framerate 30 -i frames/%05d.png -c:v libx264 -preset slow -crf 20 \
      -pix_fmt yuv420p -movflags +faststart ../memclaw-demo.mp4
  mkdir -p w1600 && ffmpeg -i frames/%05d.png -vf scale=1600:-2:flags=lanczos w1600/%05d.png
  img2webp -loop 0 -sharp_yuv -kmin 5 -kmax 10 -d 33 -lossy -exact -q 75 -m 4 \
      w1600/*.png -o ../memclaw-demo.webp

Without img2webp (libwebp's CLI), a close equivalent (no -sharp_yuv, PIL's
Lanczos resize) comes from

  uv run --with webp python capture.py webp                        -> ../memclaw-demo.webp

The regular keyframes (-kmax 10) matter: without them lossy errors pile up
in static areas and show as blocky patches.

Uses the locally installed Google Chrome, or Playwright's bundled Chromium
(`playwright install chromium`) when Chrome is missing.
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
FPS, DURATION, SCALE = 30, 30.9, 1.5


def encode_webp() -> None:
    """img2webp's settings via the libwebp bindings, one frame in memory at a time."""
    import webp
    from PIL import Image

    files = sorted((HERE / "frames").glob("*.png"))
    opts = webp.WebPAnimEncoderOptions.new()
    opts.ptr.kmin, opts.ptr.kmax = 5, 10
    config = webp.WebPConfig.new(quality=75, method=4)
    enc = None
    for i, f in enumerate(files):
        with Image.open(f) as im:
            frame = im.convert("RGB").resize((1600, 900), Image.LANCZOS)
        enc = enc or webp.WebPAnimEncoder.new(*frame.size, opts)
        enc.encode_frame(webp.WebPPicture.from_pil(frame), round(i * 1000 / FPS), config)
    anim = enc.assemble(round(len(files) * 1000 / FPS))
    (HERE.parent / "memclaw-demo.webp").write_bytes(anim.buffer())


def main() -> None:
    mode = sys.argv[1]
    if mode == "webp":
        return encode_webp()
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:  # no Google Chrome: use Playwright's bundled Chromium
            browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=SCALE)
        page.goto((HERE / "index.html").as_uri())
        page.evaluate("window.ready")
        if mode == "preview":
            for t in sys.argv[2:]:
                page.evaluate(f"render({float(t)})")
                page.screenshot(path=str(HERE / f"preview_{t}.png"))
        else:
            out = HERE / "frames"
            out.mkdir(exist_ok=True)
            for i in range(int(FPS * DURATION)):
                page.evaluate(f"render({i / FPS})")
                page.screenshot(path=str(out / f"{i:05d}.png"))
        browser.close()


if __name__ == "__main__":
    main()
