#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
点亮城市 · Cedar Shed 卡点视频生成器（纯代码，无需剪辑软件）

用法示例：
  python lightup_video.py \
    --assets ../demo/assets \
    --out ../demo/output/城市点亮_演示版.mp4 \
    --bpm 128 --beats 5,7,5,4,4,6 --music auto

规则：
 - 每个地标镜头先播放完整黑白画面，第 1 拍后主体恢复彩色，随后每一拍点亮一块区域
 - 点亮瞬间略微过曝（模拟开灯），随即回落到正常亮度
 - 未点亮区域保持黑白，最后一次点亮让整幅画面恢复彩色
 - 每个镜头带轻微缓推，镜头之间硬切，字幕在左下角
 - 音乐：--music auto 用内置合成节拍；--music 文件路径 则自动检测节拍并对齐
"""
import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, signal

try:
    RESAMPLE = Image.Resampling.LANCZOS
    BICUBIC = Image.Resampling.BICUBIC
except AttributeError:  # 旧版 Pillow
    RESAMPLE = Image.LANCZOS
    BICUBIC = Image.BICUBIC

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


# ----------------------------------------------------------------------------- 基础
def load_cover(path, size):
    w, h = size
    im = Image.open(path).convert("RGB")
    iw, ih = im.size
    s = max(w / iw, h / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    im = im.resize((nw, nh), RESAMPLE)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return im.crop((x0, y0, x0 + w, y0 + h))


def get_font(size_px):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size_px)
            except Exception:
                pass
    return ImageFont.load_default()


def label_from_filename(path):
    name = os.path.splitext(os.path.basename(path))[0]
    name = re.sub(r"^[\d_\-\s]+", "", name)
    return name or "地标"


# ----------------------------------------------------------------------------- 区域分割
def build_light_masks(im, n_groups):
    """把画面里的彩色灯光像素分成 n_groups 个区域，按「中心主体优先、由近及远」排序。
    返回 (list[np.float32 mask], final_mask)，mask 为 0~1 的浮点软边蒙版。
    """
    w, h = im.size
    rgb = np.asarray(im).astype(np.float32) / 255.0
    v = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    chroma = v - mn
    sat = chroma / (v + 1e-5)

    mask = ((v > 0.38) & (chroma > 0.11)) | (v > 0.72) | ((v > 0.30) & (sat > 0.55))
    # 天空留到最后整体恢复颜色：蓝色夜空不进前置分区，避免出现"云朵边"色块
    rows = np.arange(h)[:, None]
    sky_like = (rows < 0.55 * h) & (rgb[..., 2] > rgb[..., 0] * 1.12) & (v < 0.80)
    mask &= ~sky_like
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5)))
    mask = ndimage.binary_fill_holes(mask)

    lab, n = ndimage.label(mask)
    if n == 0:
        full = np.ones((h, w), np.float32)
        return [], full

    slices = ndimage.find_objects(lab)
    min_area = 0.0004 * w * h
    comps = []
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub = lab[sl] == idx
        area = int(sub.sum())
        if area < min_area:
            continue
        # 贴着画面上边缘的大块（天空、远景夜幕）不参与分区点亮，留到最终全亮
        if sl[0].start <= 1 and area > 0.015 * w * h:
            continue
        if sl[0].start <= 1 and (sl[0].stop - sl[0].start) > 0.25 * h:
            continue
        # 上半幅里又宽又扁的横条（余晖、海天交界的蓝色天带）同样不进前置分区
        if sl[0].start < 0.50 * h and (sl[0].stop - sl[0].start) < 0.10 * h and (sl[1].stop - sl[1].start) > 0.10 * w:
            continue
        ys, xs = np.nonzero(sub)
        cy = ys.mean() + sl[0].start
        cx = xs.mean() + sl[1].start
        dx = (cx - w / 2) / (w / 2)
        dy = (cy - h / 2) / (h / 2)
        dist = math.hypot(dx * 0.9, dy * 0.75) / 1.2
        an = min(1.0, area / (0.04 * w * h))
        priority = dist - 0.55 * math.sqrt(an)  # 中心且面积大的优先
        comps.append((priority, idx, sl, area))

    if not comps:
        full = np.ones((h, w), np.float32)
        return [], full

    comps.sort(key=lambda t: t[0])
    if n_groups <= 0:
        n_groups = 1
    total = sum(c[3] for c in comps)
    target = total / n_groups

    groups, cur, acc = [], np.zeros((h, w), bool), 0
    for priority, idx, sl, area in comps:
        cur[sl] |= (lab[sl] == idx)
        acc += area
        if len(groups) < n_groups - 1 and acc >= target * (len(groups) + 1):
            groups.append(cur)
            cur = np.zeros((h, w), bool)
    if cur.any():
        groups.append(cur)

    # 不足的组用空数组补齐（交给最终全亮处理）
    while len(groups) < n_groups:
        groups.append(np.zeros((h, w), bool))

    union = np.zeros((h, w), bool)
    out = []
    for g in groups[:n_groups]:
        union |= g
        f = ndimage.gaussian_filter(g.astype(np.float32), 1.1)
        out.append(np.clip(f, 0, 1))
    final = np.clip(1.0 - ndimage.gaussian_filter(union.astype(np.float32), 1.1), 0, 1)
    return out, final


# ----------------------------------------------------------------------------- 音频
def synthesize_beat(total_dur, bpm, sr=44100, path=None):
    """合成一段带明确鼓点的配乐，时长 = total_dur + 0.4s，节拍严格落在 k*60/bpm。"""
    beat = 60.0 / bpm
    dur = total_dur + 0.4
    n = int(dur * sr)
    mix = np.zeros(n, np.float32)
    rng = np.random.default_rng(7)

    def add(sig, t0, gain):
        i0 = int(t0 * sr)
        i1 = min(n, i0 + len(sig))
        if i1 > i0:
            mix[i0:i1] += sig[: i1 - i0] * gain

    # kick：每拍一记
    kt = np.arange(int(0.4 * sr)) / sr
    kick = np.sin(2 * np.pi * (45 * kt + 85 * (1 - np.exp(-kt * 28)) / 28)) * np.exp(-kt * 11)
    # clap：2、4 拍
    ct = np.arange(int(0.18 * sr)) / sr
    clap = rng.standard_normal(len(ct)).astype(np.float32)
    clap = ndimage.gaussian_filter1d(clap, 2) * np.exp(-ct * 26)
    # hat：反拍
    ht = np.arange(int(0.05 * sr)) / sr
    hat = rng.standard_normal(len(ht)).astype(np.float32)
    hat = ndimage.gaussian_filter1d(hat, 0.6) * np.exp(-ht * 95)
    # bass：每拍一个跟拍低音
    bt = np.arange(int(0.42 * sr)) / sr
    def bass_note(freq):
        return (np.sin(2 * np.pi * freq * bt) + 0.35 * np.sin(2 * np.pi * 2 * freq * bt)) * np.exp(-bt * 6)

    # 和弦 pad：每 4 拍换一次（Am - F - C - G）
    chords = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
    roots = [110.0, 87.31, 130.81, 98.0]

    n_beats = int(math.ceil(dur / beat)) + 1
    for k in range(n_beats):
        t = k * beat
        if t >= dur:
            break
        add(kick, t, 0.85)
        if k % 4 in (1, 3):
            add(clap, t, 0.42)
        add(hat, t + beat / 2, 0.16)
        add(bass_note(roots[(k // 4) % 4]), t, 0.30)

    # pad（整段铺底）
    for k in range(0, n_beats, 4):
        t = k * beat
        if t >= dur:
            break
        seg_len = min(4 * beat + 0.3, dur - t)
        tt = np.arange(int(seg_len * sr)) / sr
        env = np.minimum(1.0, tt / 0.25) * np.minimum(1.0, (seg_len - tt) / 0.3)
        pad = np.zeros(len(tt), np.float32)
        for f in chords[(k // 4) % 4]:
            pad += np.sin(2 * np.pi * f * tt) * 0.5 + np.sin(2 * np.pi * f * 1.003 * tt) * 0.3
        add((pad * env).astype(np.float32), t, 0.075)

    mix = np.tanh(mix * 1.25)
    mix = mix / (np.max(np.abs(mix)) + 1e-6) * 0.88
    # 淡出结尾
    fade = int(0.35 * sr)
    mix[-fade:] *= np.linspace(1, 0, fade)

    if path is None:
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
    stereo = np.stack([mix, mix], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def detect_beats(audio_path, sr=22050, bpm=None):
    """读取音频并检测节拍时间（秒）。先用 ffmpeg 解码为单声道 wav。"""
    import scipy.io.wavfile as wavfile
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", audio_path, "-ac", "1", "-ar", str(sr), tmp],
        check=True,
    )
    rate, data = wavfile.read(tmp)
    os.remove(tmp)
    y = data.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y /= (np.max(np.abs(y)) + 1e-6)

    hop, win = 256, 1024
    n_frames = 1 + (len(y) - win) // hop
    frames = np.lib.stride_tricks.sliding_window_view(y, win)[::hop][:n_frames]
    spec = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1))
    # 低频（底鼓）权重更高
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    w = np.exp(-freqs / 240.0)
    env = (spec * w).sum(axis=1)
    flux = np.maximum(0, np.diff(env, prepend=env[0]))
    flux = ndimage.gaussian_filter1d(flux, 1.2)

    hop_s = hop / sr
    if bpm and bpm > 0:
        # 手动给出 BPM（如查到的官方速度 143）时直接按该速度铺网格，只找相位
        beat_frames = (60.0 / bpm) / hop_s
    else:
        # 用自相关估计"一拍"的长度（0.30~0.80 秒，对应 75~200 BPM），避免把八分音符误当一拍
        lo, hi = int(0.30 / hop_s), int(0.80 / hop_s)
        f = flux - flux.mean()
        best_lag, best_score = lo, -1e18
        for lag in range(lo, hi + 1):
            a = f[:-lag]
            b = f[lag:]
            ac = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            prior = 1.0 + 0.08 * math.exp(-((lag * hop_s - 0.4286) / 0.03) ** 2)
            if ac * prior > best_score:
                best_score, best_lag = ac * prior, lag
        lagf = float(best_lag)
        if 1 < best_lag < hi:
            c0 = float(np.dot(f[:-(best_lag + 1)], f[best_lag + 1:]))
            c1 = float(np.dot(f[:-best_lag], f[best_lag:]))
            c2 = float(np.dot(f[:-(best_lag - 1)], f[best_lag - 1:]))
            denom = (c0 - 2 * c1 + c2)
            if abs(denom) > 1e-9:
                lagf = best_lag + 0.5 * (c0 - c2) / denom
        beat_frames = lagf
    # 找相位：让网格尽量落在强拍（低频能量突增）上
    best_off, best_sum = 0, -1e18
    step_i = max(1, int(round(beat_frames)))
    n_grid = max(1, int(len(flux) // beat_frames))
    for off in range(step_i):
        idx = (off + beat_frames * np.arange(n_grid)).astype(int)
        idx = idx[idx < len(flux)]
        if len(idx) == 0:
            continue
        s = float(flux[idx].sum())
        if s > best_sum:
            best_sum, best_off = s, off
    t_start = best_off * hop_s
    step = beat_frames * hop_s
    dur = len(y) / sr
    grid = []
    t = t_start
    while t < dur - 0.05:
        grid.append(float(t))
        t += step
    if len(grid) < 3:
        raise RuntimeError("节拍检测失败：请换一首鼓点更明显的音乐")
    return grid, step


# ----------------------------------------------------------------------------- 渲染
def parse_size(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True, help="图片素材文件夹（按文件名排序）")
    ap.add_argument("--out", required=True, help="输出 mp4 路径")
    ap.add_argument("--labels", default="", help="地名字幕，逗号分隔；不填则取文件名")
    ap.add_argument("--music", default="auto", help="auto=合成节拍；或给出音频路径")
    ap.add_argument("--bpm", type=float, default=128.0, help="auto 模式的 BPM")
    ap.add_argument("--music-bpm", type=float, default=0.0, help="外部音乐已知速度时填写（如 143），不填则自动检测")
    ap.add_argument("--beats", default="", help="每个镜头的拍数，如 5,7,5,4,4,6")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=18)
    args = ap.parse_args()

    size = parse_size(args.size)
    w, h = size

    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    images = sorted(
        os.path.join(args.assets, f)
        for f in os.listdir(args.assets)
        if f.lower().endswith(exts)
    )
    if not images:
        sys.exit("assets 文件夹里没有图片")

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    if len(labels) != len(images):
        labels = [label_from_filename(p) for p in images]

    n_shots = len(images)
    if args.beats.strip():
        weights = [int(x) for x in args.beats.split(",")]
        if len(weights) != n_shots:
            sys.exit(f"--beats 需要 {n_shots} 个数")
    else:
        base = [5, 7, 5, 4, 4, 6]
        weights = [base[i % len(base)] for i in range(n_shots)]

    # ---------- 节拍 & 音频 ----------
    tmp_audio = None
    audio_ss = 0.0
    if args.music == "auto":
        beat = 60.0 / args.bpm
        beat_times = [k * beat for k in range(sum(weights) + 2)]
        total_dur = sum(weights) * beat
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        tmp_audio = synthesize_beat(total_dur, args.bpm, path=tmp)
        audio_path = tmp_audio
    else:
        beat_times, beat = detect_beats(args.music, bpm=args.music_bpm if args.music_bpm > 0 else None)
        # 让视频第 0 帧对齐到第一个强拍：音频也从该强拍起播
        audio_ss = beat_times[0]
        beat_times = [t - audio_ss for t in beat_times]
        audio_path = args.music

    beat_idx = 0
    shots = []
    for i in range(n_shots):
        nb = weights[i]
        if beat_idx + nb > len(beat_times):
            beat_times += [beat_times[-1] + beat * k for k in range(1, nb + 5)]
        t0 = beat_times[beat_idx]
        t1 = beat_times[beat_idx + nb]
        shots.append((images[i], labels[i], t0, t1, nb))
        beat_idx += nb

    video_len = shots[-1][3] if args.music == "auto" else shots[-1][3] + beat

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    font = get_font(max(20, int(h * 0.042)))

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(args.fps), "-i", "-",
        "-ss", f"{audio_ss:.4f}", "-i", audio_path,
        "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{video_len:.3f}",
        "-movflags", "+faststart", args.out,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for shot_i, (image_path, label, t0, t1, nb) in enumerate(shots):
        im = load_cover(image_path, size)
        rgb = np.asarray(im).astype(np.float32) / 255.0
        lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        gray = np.clip(lum * 0.80, 0, 1)
        unlit = np.stack([gray * 0.96, gray * 1.0, gray * 1.05], axis=-1)
        lit = np.clip((rgb - 0.5) * 1.08 + 0.52, 0, 1)

        n_events = max(1, nb - 1)          # 第 0 拍纯黑白，之后每拍一次点亮
        n_groups = n_events - 1            # 最后一次定为整幅全亮
        group_masks, final_mask = build_light_masks(im, max(1, n_groups))

        events = []
        for j in range(n_events):
            t_ev = t0 + (j + 1) * beat
            is_final = (j == n_events - 1)
            if is_final:
                m = final_mask
                strength = 0.30
            else:
                m = group_masks[j] if j < len(group_masks) else final_mask
                strength = 0.90
            events.append((t_ev, m, strength, is_final))

        # 只有最后一个镜头多留一拍收尾（让全彩画面停一下）；中间镜头必须严格在 t1 切走，否则画面会越走越落后于音乐
        t_end = t1 + beat if (args.music != "auto" and shot_i == n_shots - 1) else t1
        n_frames = max(1, int(round((t_end - t0) * args.fps)))
        zoom_max = 0.055

        for fi in range(n_frames):
            t = t0 + fi / args.fps
            alpha = np.zeros((h, w), np.float32)
            flash = np.zeros((h, w), np.float32)
            for t_ev, m, strength, is_final in events:
                dt = t - t_ev
                if dt < -1e-6:
                    continue
                a = float(np.clip(dt / 0.09, 0.0, 1.0))
                alpha += a * m
                if dt < 0.45:
                    flash = np.maximum(flash, m * strength * math.exp(-dt / 0.085))
            alpha = np.clip(alpha, 0, 1)
            frame = unlit * (1 - alpha[..., None]) + lit * alpha[..., None]
            frame = frame * (1.0 + 0.55 * flash[..., None])
            frame = np.clip(frame, 0, 1) * 255.0
            frame_im = Image.fromarray(frame.astype(np.uint8))

            # 缓推
            z = 1.0 + zoom_max * (fi / max(1, n_frames - 1))
            cw, ch = w / z, h / z
            x0, y0 = (w - cw) / 2, (h - ch) / 2
            frame_im = frame_im.resize((w, h), BICUBIC, box=(x0, y0, x0 + cw, y0 + ch))

            # 左下角地名字幕
            draw = ImageDraw.Draw(frame_im)
            tx, ty = int(w * 0.028), int(h - font.size * 1.9)
            draw.text((tx, ty), label, font=font, fill=(255, 255, 255),
                      stroke_width=2, stroke_fill=(0, 0, 0))
            proc.stdin.write(frame_im.tobytes())

        print(f"镜头 [{label}] 完成：{nb} 拍，{n_frames} 帧，点亮事件 {n_events} 次")

    proc.stdin.close()
    ret = proc.wait()
    if tmp_audio and os.path.exists(tmp_audio):
        os.remove(tmp_audio)
    if ret != 0:
        sys.exit(f"ffmpeg 退出码 {ret}")
    print("成片已输出：", args.out)


if __name__ == "__main__":
    main()
