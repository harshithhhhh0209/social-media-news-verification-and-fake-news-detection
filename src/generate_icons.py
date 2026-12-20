"""Generate crisp high-DPI app icons for PWA (Android/iOS) and Windows Desktop."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent.parent
ICONS_DIR = BASE_DIR / "static" / "icons"


def _draw_gradient_bg(size: int, rounded: bool = True) -> Image.Image:
    """Render a smooth diagonal indigo-to-emerald brand gradient."""
    grad = Image.new("RGBA", (size, size), (0, 0, 0, 255))
    px = grad.load()

    c1 = (29, 78, 216)   # #1d4ed8 (trust indigo)
    c2 = (13, 128, 84)   # #0d8054 (verified emerald)
    denom = max((size - 1) * 2, 1)
    for y in range(size):
        row_t = y / denom
        for x in range(size):
            t = row_t + (x / denom)
            # Subtle radial lightness lift near top-left for modern depth
            lift = max(0.0, 1.0 - ((x / size) ** 2 + (y / size) ** 2) ** 0.5) * 0.14
            r = min(255, int(c1[0] + (c2[0] - c1[0]) * t + 255 * lift))
            g = min(255, int(c1[1] + (c2[1] - c1[1]) * t + 255 * lift))
            b = min(255, int(c1[2] + (c2[2] - c1[2]) * t + 255 * lift))
            px[x, y] = (r, g, b, 255)

    if not rounded:
        return grad

    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * 0.22), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(grad, (0, 0), mask)
    return out


def render_icon(final_size: int, maskable: bool = False) -> Image.Image:
    """Render the VeriCheck shield-checkmark icon with proper alpha compositing."""
    scale = 4
    s = final_size * scale
    base = _draw_gradient_bg(s, rounded=not maskable)

    # Shield geometry (scaled inside safe zone for maskable Android icons)
    cx = s / 2.0
    if maskable:
        top, bottom, half_w = s * 0.26, s * 0.76, s * 0.23
    else:
        top, bottom, half_w = s * 0.19, s * 0.82, s * 0.29

    h = bottom - top
    shield_points = [
        (cx, top),
        (cx + half_w, top + h * 0.14),
        (cx + half_w * 0.96, top + h * 0.50),
        (cx + half_w * 0.72, top + h * 0.74),
        (cx + half_w * 0.36, top + h * 0.90),
        (cx, bottom),
        (cx - half_w * 0.36, top + h * 0.90),
        (cx - half_w * 0.72, top + h * 0.74),
        (cx - half_w * 0.96, top + h * 0.50),
        (cx - half_w, top + h * 0.14),
    ]

    # Separate translucent fill layer
    fill_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fill_layer)
    fdraw.polygon(shield_points, fill=(255, 255, 255, 42))
    composed = Image.alpha_composite(base, fill_layer)

    # Crisp shield outline + rounded-joint checkmark layer
    stroke_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(stroke_layer)
    outline_w = int(s * (0.048 if maskable else 0.054))

    # Draw closed shield outline cleanly using line + joint circles
    closed_pts = shield_points + [shield_points[0]]
    sdraw.line(closed_pts, fill=(255, 255, 255, 255), width=outline_w, joint="curve")
    jr = outline_w / 2.0
    for px, py in shield_points:
        sdraw.ellipse([px - jr, py - jr, px + jr, py + jr], fill=(255, 255, 255, 255))

    # Bold crisp checkmark centered inside shield
    check_pts = [
        (cx - half_w * 0.42, top + h * 0.50),
        (cx - half_w * 0.10, top + h * 0.66),
        (cx + half_w * 0.46, top + h * 0.35),
    ]
    check_w = int(s * (0.056 if maskable else 0.064))
    cr = check_w / 2.0
    sdraw.line(check_pts, fill=(255, 255, 255, 255), width=check_w, joint="curve")
    for px, py in check_pts:
        sdraw.ellipse([px - cr, py - cr, px + cr, py + cr], fill=(255, 255, 255, 255))

    composed = Image.alpha_composite(composed, stroke_layer)
    return composed.resize((final_size, final_size), Image.Resampling.LANCZOS)


def main() -> None:
    ICONS_DIR.mkdir(parents=True, exist_ok=True)

    icon_512 = render_icon(512, maskable=False)
    icon_512.save(ICONS_DIR / "icon-512.png", format="PNG")
    icon_512.resize((192, 192), Image.Resampling.LANCZOS).save(ICONS_DIR / "icon-192.png", format="PNG")
    icon_512.resize((180, 180), Image.Resampling.LANCZOS).save(ICONS_DIR / "apple-touch-icon.png", format="PNG")
    icon_512.resize((32, 32), Image.Resampling.LANCZOS).save(ICONS_DIR / "favicon-32.png", format="PNG")

    maskable_512 = render_icon(512, maskable=True)
    maskable_512.save(ICONS_DIR / "icon-maskable-512.png", format="PNG")

    icon_512.save(
        ICONS_DIR / "vericheck.ico",
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Generated polished VeriCheck icons in {ICONS_DIR}")


if __name__ == "__main__":
    main()
