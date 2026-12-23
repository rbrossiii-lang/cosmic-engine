#!/usr/bin/env python3
"""
Reusable Visual & Narrated Video Digest Builder for Cosmic Engine (Mission Spine II).

Turns a plain-English `storyboard.json` + Nano Banana illustrated scenes into:
  1. A smooth 1280x720 MP4 explainer video with warm spoken narration (gTTS with
     offline espeak-ng fallback), gentle Ken Burns camera motion, soft crossfades,
     minimal top-left chapter pills, crisp bottom subtitles, and a quiet ambient pad.
  2. A single-page `visual_storyboard.png` poster showing the whole story at a glance.

Usage:
  /home/antigravity/.venv-cosmo/bin/python scripts/build_video_digest.py \
      results/rung2_water_and_food/digest/storyboard.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import textwrap
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
FONT_REG_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = FONT_BOLD_CANDIDATES if bold else FONT_REG_CANDIDATES
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def ffprobe_duration_s(media_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return max(0.5, float(out))


def synthesize_voice(text: str, out_wav: Path, engine: str = "auto") -> str:
    """Synthesize warm narration to 44.1kHz mono WAV. Returns engine actually used."""
    raw_mp3 = out_wav.with_suffix(".mp3")
    raw_wav = out_wav.with_suffix(".raw.wav")
    used = ""

    if engine in ("auto", "gtts"):
        try:
            from gtts import gTTS  # noqa: PLC0415

            tts = gTTS(text=text, lang="en", tld="com", slow=False)
            tts.save(str(raw_mp3))
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_mp3),
                    "-ar",
                    "44100",
                    "-ac",
                    "1",
                    "-filter:a",
                    "atempo=1.04,loudnorm=I=-16:TP=-1.5:LRA=11",
                    str(out_wav),
                ],
                check=True,
            )
            used = "gtts"
        except Exception as exc:
            if engine == "gtts":
                raise
            print(f"[warn] gTTS failed ({exc}); falling back to offline espeak-ng.", file=sys.stderr)

    if not used:
        subprocess.run(
            ["espeak-ng", "-s", "158", "-p", "46", "-w", str(raw_wav), text],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_wav),
                "-ar",
                "44100",
                "-ac",
                "1",
                "-filter:a",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                str(out_wav),
            ],
            check=True,
        )
        used = "espeak-ng"

    for tmp in (raw_mp3, raw_wav):
        if tmp.exists():
            tmp.unlink()
    return used


def make_ambient_bed(duration_s: float, out_wav: Path, sample_rate: int = 44100) -> None:
    """Create a very soft warm chord pad underneath narration (-27 dB relative)."""
    n = int(duration_s * sample_rate)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    # Soft Cmaj7-ish low drone gently swelling
    freqs = (130.81, 164.81, 196.00, 246.94)
    bed = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(freqs):
        lfo = 0.72 + 0.28 * np.sin(2.0 * math.pi * (0.045 + 0.011 * i) * t + i * 1.1)
        bed += lfo * np.sin(2.0 * math.pi * f * t + i * 0.7)
    bed /= max(len(freqs), 1)
    # Fade in / out 1.5 s
    fade_n = min(int(1.5 * sample_rate), n // 4)
    if fade_n > 0:
        env = np.ones(n, dtype=np.float32)
        env[:fade_n] = np.linspace(0.0, 1.0, fade_n)
        env[-fade_n:] = np.linspace(1.0, 0.0, fade_n)
        bed *= env
    pcm = np.clip(bed * 0.028 * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def render_overlay_png(
    width: int,
    height: int,
    step_label: str,
    title: str,
    caption: str,
    scene_idx: int,
    total_scenes: int,
    out_png: Path,
) -> None:
    """Create a transparent RGBA overlay with crisp chapter pill, progress dots & subtitle bar."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Subtle top & bottom gradient scrims for effortless readability
    for y in range(110):
        alpha = int(125 * (1.0 - y / 110.0) ** 1.4)
        draw.line([(0, y), (width, y)], fill=(8, 12, 20, alpha))
    for y in range(height - 170, height):
        frac = (y - (height - 170)) / 170.0
        alpha = int(205 * (frac**1.25))
        draw.line([(0, y), (width, y)], fill=(8, 12, 20, alpha))

    font_pill = load_font(18, bold=True)
    font_title = load_font(28, bold=True)
    font_sub = load_font(25, bold=False)

    # Top-left chapter pill
    pill_text = step_label.upper()
    px, py = 36, 26
    bbox = draw.textbbox((0, 0), pill_text, font=font_pill)
    pw = bbox[2] - bbox[0] + 28
    ph = bbox[3] - bbox[1] + 14
    draw.rounded_rectangle([px, py, px + pw, py + ph], radius=ph // 2, fill=(217, 155, 56, 235))
    draw.text((px + 14, py + 5), pill_text, font=font_pill, fill=(14, 17, 22, 255))

    # Title next to pill
    tx = px + pw + 18
    draw.text((tx + 1, py + 2), title, font=font_title, fill=(0, 0, 0, 150))
    draw.text((tx, py + 1), title, font=font_title, fill=(244, 247, 250, 255))

    # Top-right progress dots
    dot_r = 6
    gap = 20
    start_x = width - 40 - (total_scenes - 1) * gap
    cy = py + ph // 2
    for i in range(total_scenes):
        cx = start_x + i * gap
        color = (217, 155, 56, 255) if i == scene_idx else (
            (108, 214, 172, 220) if i < scene_idx else (255, 255, 255, 95)
        )
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=color)

    # Bottom subtitle bar (wrapped cleanly to max 2 lines)
    wrapped = textwrap.wrap(caption, width=64)[:3]
    line_heights = []
    line_widths = []
    for line in wrapped:
        lb = draw.textbbox((0, 0), line, font=font_sub)
        line_widths.append(lb[2] - lb[0])
        line_heights.append(lb[3] - lb[1])
    total_th = sum(line_heights) + max(0, len(wrapped) - 1) * 10
    box_w = min(width - 80, max(line_widths) + 56)
    box_h = total_th + 28
    bx = (width - box_w) // 2
    by = height - box_h - 26
    draw.rounded_rectangle(
        [bx, by, bx + box_w, by + box_h],
        radius=16,
        fill=(10, 14, 22, 215),
        outline=(255, 255, 255, 42),
        width=2,
    )
    cur_y = by + 13
    for line, lw, lh in zip(wrapped, line_widths, line_heights):
        lx = (width - lw) // 2
        draw.text((lx, cur_y), line, font=font_sub, fill=(242, 245, 248, 255))
        cur_y += lh + 10

    img.save(out_png)


def render_scene_clip(
    image_path: Path,
    overlay_png: Path,
    audio_wav: Path,
    out_mp4: Path,
    width: int,
    height: int,
    fps: int,
    zoom_dir: str,
    pad_tail_s: float = 0.45,
) -> float:
    """Render one animated Ken Burns + overlay + voiceover clip. Returns exact duration."""
    aud_dur = ffprobe_duration_s(audio_wav)
    clip_dur = aud_dur + pad_tail_s
    frames = max(int(math.ceil(clip_dur * fps)), fps)

    # Upscale source first so zoompan stays silky-smooth without shimmer
    pre_w, pre_h = width * 2, height * 2
    if zoom_dir == "in":
        z_expr = f"1.0+0.075*(on/{frames})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif zoom_dir == "out":
        z_expr = f"1.075-0.075*(on/{frames})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif zoom_dir == "pan_right":
        z_expr = "1.07"
        x_expr = f"(iw-iw/zoom)*(on/{frames})"
        y_expr = "ih/2-(ih/zoom/2)"
    else:
        z_expr = "1.07"
        x_expr = f"(iw-iw/zoom)*(1-on/{frames})"
        y_expr = "ih/2-(ih/zoom/2)"

    fc = (
        f"[0:v]scale={pre_w}:{pre_h}:force_original_aspect_ratio=increase,"
        f"crop={pre_w}:{pre_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={width}x{height}:fps={fps},"
        f"fade=t=in:st=0:d=0.45,fade=t=out:st={max(0.1, clip_dur - 0.45):.3f}:d=0.45[bg];"
        f"[bg][1:v]overlay=0:0:format=auto[v];"
        f"[2:a]apad=pad_dur={pad_tail_s:.3f}[a]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            str(image_path),
            "-loop",
            "1",
            "-i",
            str(overlay_png),
            "-i",
            str(audio_wav),
            "-filter_complex",
            fc,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            f"{clip_dur:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "1",
            str(out_mp4),
        ],
        check=True,
    )
    return clip_dur


def build_storyboard_poster(
    spec: dict[str, Any],
    base_dir: Path,
    out_png: Path,
) -> None:
    """Create one crisp glanceable visual storyboard poster from all Nano Banana scenes."""
    scenes = spec["scenes"]
    n = len(scenes)
    cols = 2 if n <= 4 else 3
    rows = int(math.ceil(n / cols))
    tile_w, tile_h = 640, 360
    cap_h = 92
    pad = 28
    header_h = 112
    footer_h = 46

    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + rows * (tile_h + cap_h + pad) + footer_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 22))
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(34, bold=True)
    f_sub = load_font(20, bold=False)
    f_pill = load_font(15, bold=True)
    f_card_t = load_font(19, bold=True)
    f_card_c = load_font(16, bold=False)
    f_foot = load_font(15, bold=False)

    draw.text((pad, 26), spec["title"], font=f_title, fill=(244, 246, 248))
    draw.text((pad, 70), spec.get("subtitle", ""), font=f_sub, fill=(164, 178, 196))
    draw.line([(pad, header_h - 10), (canvas_w - pad, header_h - 10)], fill=(48, 56, 68), width=2)

    for idx, sc in enumerate(scenes):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + r * (tile_h + cap_h + pad)

        draw.rounded_rectangle(
            [x0, y0, x0 + tile_w, y0 + tile_h + cap_h],
            radius=16,
            fill=(22, 27, 34),
            outline=(58, 68, 82),
            width=2,
        )
        im = Image.open(base_dir / sc["image"]).convert("RGB")
        im_ratio = im.width / im.height
        tgt_ratio = tile_w / tile_h
        if im_ratio > tgt_ratio:
            new_h = tile_h
            new_w = int(im_ratio * new_h)
        else:
            new_w = tile_w
            new_h = int(new_w / im_ratio)
        im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        left = (new_w - tile_w) // 2
        top = (new_h - tile_h) // 2
        im = im.crop((left, top, left + tile_w, top + tile_h))

        mask = Image.new("L", (tile_w, tile_h), 0)
        md = ImageDraw.Draw(mask)
        md.rounded_rectangle([0, 0, tile_w, tile_h + 18], radius=16, fill=255)
        canvas.paste(im, (x0, y0), mask)

        # Pill badge
        pill = sc["step_label"].upper()
        pb = draw.textbbox((0, 0), pill, font=f_pill)
        pw = pb[2] - pb[0] + 20
        ph = pb[3] - pb[1] + 10
        draw.rounded_rectangle([x0 + 14, y0 + 14, x0 + 14 + pw, y0 + 14 + ph], radius=ph // 2, fill=(217, 155, 56))
        draw.text((x0 + 24, y0 + 18), pill, font=f_pill, fill=(14, 17, 22))

        draw.text((x0 + 16, y0 + tile_h + 10), sc["title"], font=f_card_t, fill=(240, 244, 248))
        short = textwrap.wrap(sc.get("poster_caption", sc["caption"]), width=62)[:2]
        cy = y0 + tile_h + 38
        for ln in short:
            draw.text((x0 + 16, cy), ln, font=f_card_c, fill=(176, 188, 204))
            cy += 22

    # Optional bottom-right next-step card when grid has 1 empty cell
    if n < rows * cols:
        idx = n
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + r * (tile_h + cap_h + pad)
        draw.rounded_rectangle(
            [x0, y0, x0 + tile_w, y0 + tile_h + cap_h],
            radius=16,
            fill=(24, 31, 40),
            outline=(217, 155, 56),
            width=2,
        )
        draw.text((x0 + 36, y0 + 58), spec.get("summary_card_kicker", "WHERE WE ARE NOW"), font=f_pill, fill=(217, 155, 56))
        f_big = load_font(30, bold=True)
        y_txt = y0 + 96
        for ln in textwrap.wrap(spec.get("summary_card_title", ""), width=30):
            draw.text((x0 + 36, y_txt), ln, font=f_big, fill=(244, 247, 250))
            y_txt += 40
        y_txt += 18
        for bullet in spec.get("summary_card_bullets", []):
            for b_ln in textwrap.wrap(f"• {bullet}", width=48):
                draw.text((x0 + 36, y_txt), b_ln, font=f_sub, fill=(195, 208, 222))
                y_txt += 30
            y_txt += 10

    foot = spec.get("footer", "Cosmic Engine — Visual Morning & Evening Digest (Plain English, Zero Jargon)")
    draw.text((pad, canvas_h - 32), foot, font=f_foot, fill=(122, 136, 154))
    canvas.save(out_png, quality=95)


def build_video(storyboard_path: Path, engine: str = "auto") -> dict[str, Any]:
    spec = json.loads(storyboard_path.read_text(encoding="utf-8"))
    base_dir = storyboard_path.parent
    width = int(spec.get("width", 1280))
    height = int(spec.get("height", 720))
    fps = int(spec.get("fps", 24))

    out_video = base_dir / spec.get("output_video", "summary_video.mp4")
    out_poster = base_dir / spec.get("output_poster", "visual_storyboard.png")
    scenes = spec["scenes"]
    zoom_cycle = ("in", "pan_right", "out", "pan_left")
    engines_used: list[str] = []

    with tempfile.TemporaryDirectory(prefix="cosmic_digest_") as tmpdir:
        tmp = Path(tmpdir)
        clip_paths: list[Path] = []
        total_dur = 0.0

        for idx, sc in enumerate(scenes):
            wav = tmp / f"voice_{idx:02d}.wav"
            ovl = tmp / f"overlay_{idx:02d}.png"
            clip = tmp / f"clip_{idx:02d}.mp4"
            used = synthesize_voice(sc["narration"], wav, engine=engine)
            engines_used.append(used)
            render_overlay_png(
                width=width,
                height=height,
                step_label=sc["step_label"],
                title=sc["title"],
                caption=sc["caption"],
                scene_idx=idx,
                total_scenes=len(scenes),
                out_png=ovl,
            )
            dur = render_scene_clip(
                image_path=base_dir / sc["image"],
                overlay_png=ovl,
                audio_wav=wav,
                out_mp4=clip,
                width=width,
                height=height,
                fps=fps,
                zoom_dir=sc.get("motion", zoom_cycle[idx % len(zoom_cycle)]),
                pad_tail_s=float(sc.get("pad_tail_s", 0.55)),
            )
            clip_paths.append(clip)
            total_dur += dur
            print(f"  scene {idx + 1}/{len(scenes)}: {sc['title']} ({dur:.1f}s, voice={used})")

        concat_txt = tmp / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in clip_paths) + "\n", encoding="utf-8")
        raw_mp4 = tmp / "raw_concat.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                str(raw_mp4),
            ],
            check=True,
        )

        # Mix subtle ambient chord pad under voiceover
        bed_wav = tmp / "ambient_bed.wav"
        make_ambient_bed(total_dur + 0.5, bed_wav)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_mp4),
                "-i",
                str(bed_wav),
                "-filter_complex",
                "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]",
                "-map",
                "0:v",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(out_video),
            ],
            check=True,
        )

    build_storyboard_poster(spec, base_dir, out_poster)

    return {
        "video_path": str(out_video),
        "video_bytes": out_video.stat().st_size,
        "poster_path": str(out_poster),
        "poster_bytes": out_poster.stat().st_size,
        "duration_s": round(ffprobe_duration_s(out_video), 2),
        "scenes": len(scenes),
        "tts_engines": sorted(set(engines_used)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build plain-English narrated MP4 + storyboard poster from Nano Banana frames.")
    parser.add_argument("storyboard", help="Path to storyboard.json")
    parser.add_argument("--voice-engine", choices=("auto", "gtts", "espeak"), default="auto")
    args = parser.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("ERROR: ffmpeg/ffprobe not installed.", file=sys.stderr)
        return 1
    info = build_video(Path(args.storyboard).resolve(), engine=args.voice_engine)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
