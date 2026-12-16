#!/usr/bin/env python3
"""Phase 3 CLI: free-form multi-line handwriting synthesis with fixed priming, baseline/slant normalization, PNG & SVG."""


import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import textwrap

os.environ["WANDB_MODE"] = "offline"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
from PIL import Image, ImageDraw
import svgwrite
import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

from iamhw.data import to_raw_strokes  # noqa: E402
from iamhw.graves_sampler import GravesSampler, encode_prompt, map_to_charset  # noqa: E402


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wrap_paragraphs(text: str, width: int = 55) -> list[str]:
    lines = []
    for raw_para in text.splitlines():
        stripped = " ".join(raw_para.strip().split())
        if not stripped:
            continue
        wrapped = textwrap.wrap(stripped, width=width, break_long_words=False, break_on_hyphens=False)
        lines.extend(wrapped if wrapped else [stripped])
    return lines


@torch.no_grad()
def _teacher_force_attention(sampler: GravesSampler, strokes_raw: np.ndarray, text: str) -> tuple[np.ndarray, str]:
    """Run teacher-forced window pass on raw strokes to get aligned (T, U) attention."""
    clean_text, _ = map_to_charset(text, sampler.charset)
    c_tensor, encoded_str = encode_prompt(clean_text, sampler.charset, append_space=True)
    c = c_tensor.to(sampler.device)
    norm_arr = sampler.norm_from_raw(strokes_raw)

    h1_state = sampler.model.get_initial_states(1)
    w = sampler.model.get_initial_window(1)
    k = torch.zeros(1, sampler.model.gaussian_components, device=sampler.device, dtype=torch.float32)
    x = torch.zeros(1, 1, 3, dtype=torch.float32, device=sampler.device)

    phis = []
    for t in range(len(norm_arr)):
        x_with_w = torch.cat([x, w], dim=-1)
        h1, h1_state = sampler.model.lstm1(x_with_w, h1_state)
        phi, w, _, _, k = sampler._window_step(h1[:, 0], c, k)
        phis.append(phi[0, 0])
        x = torch.tensor(norm_arr[t], dtype=torch.float32, device=sampler.device).view(1, 1, 3)
    return torch.stack(phis, dim=0).cpu().numpy(), clean_text


def _max_attention_stall(attention: np.ndarray) -> int:
    """Return longest consecutive step run dwelling on the same character index."""
    if len(attention) == 0:
        return 0
    idxs = attention.argmax(axis=1)
    max_run = 1
    run = 1
    for i in range(1, len(idxs)):
        if int(idxs[i]) == int(idxs[i - 1]):
            run += 1
            if run > max_run:
                max_run = run
        else:
            run = 1
    return max_run


def _extract_clean_primer_from_strokes(
    strokes_raw: np.ndarray,
    text: str,
    attention: np.ndarray,
    min_pts: int = 150,
    max_pts: int = 300,
    max_expand_pts: int = 450,
) -> tuple[np.ndarray, str]:
    """Slice points ending in a pen lift cleanly aligned at a word boundary."""
    n = len(strokes_raw)
    lifts = [int(i) for i in np.flatnonzero(strokes_raw[:, 2] > 0.5)]
    space_positions = {idx for idx, ch in enumerate(text) if ch == " "}

    best_idx = None
    best_char_len = None
    # Prefer pen-ups in [min_pts, max_pts] where attention has already advanced onto an inter-word space
    for idx in reversed(lifts):
        if not (min_pts <= (idx + 1) <= max_pts) or idx >= len(attention):
            continue
        pos = int(attention[idx].argmax())
        if pos in space_positions and pos >= 1:
            best_idx, best_char_len = idx, pos
            break
        if pos >= len(text):
            best_idx, best_char_len = idx, len(text)
            break

    # Widen search up to max_expand_pts if the first word stretched past max_pts
    if best_idx is None:
        cands = []
        expand_cap = min(n, max_expand_pts)
        for idx in lifts:
            if not (120 <= (idx + 1) <= expand_cap) or idx >= len(attention):
                continue
            pos = int(attention[idx].argmax())
            if pos in space_positions and pos >= 1:
                cands.append((idx, pos))
            elif pos >= len(text):
                cands.append((idx, len(text)))
        if cands:
            best_idx, best_char_len = min(cands, key=lambda pair: abs((pair[0] + 1) - 220))

    if best_idx is None:
        in_window = [i for i in lifts if min_pts <= (i + 1) <= max_pts]
        before_cap = [i for i in lifts if (i + 1) <= min(n, max_expand_pts)]
        best_idx = (
            in_window[-1]
            if in_window
            else (before_cap[-1] if before_cap else (lifts[-1] if lifts else min(n - 1, max_pts - 1)))
        )
        pos = int(attention[min(best_idx, len(attention) - 1)].argmax())
        if pos >= len(text):
            best_char_len = len(text)
        else:
            backward_spaces = [s for s in space_positions if 1 <= s <= pos]
            if backward_spaces:
                best_char_len = max(backward_spaces)
                matching_lifts = [
                    i for i in lifts
                    if i <= best_idx and i < len(attention) and int(attention[i].argmax()) <= best_char_len
                ]
                if matching_lifts:
                    best_idx = matching_lifts[-1]
            else:
                best_char_len = max(1, min(len(text), pos))

    primer = np.asarray(strokes_raw[:best_idx + 1], dtype=np.float64).copy()
    primer[-1, 2] = 1.0
    primer_text = text[:best_char_len].rstrip() or text[:1]
    return primer, primer_text


def select_cache_primer(
    sampler: GravesSampler,
    cache_path: Path,
    primer_line_id: str | None = None,
) -> tuple[np.ndarray, str, dict]:
    cache = torch.load(cache_path, weights_only=True)
    mean, std = cache["mean"], cache["std"]
    pool_ids = cache["validation"] or cache["train"]
    candidates = []
    for idx in pool_ids:
        rec = cache["records"][idx]
        if primer_line_id and rec["line_id"] == primer_line_id:
            candidates = [rec]
            break
        if len(rec["points"]) >= 180 and " " in rec["prompt"].strip():
            candidates.append(rec)
    assert candidates, f"No suitable primer line found in {cache_path}"
    rec = candidates[0] if primer_line_id else random.Random(17).choice(candidates[:50])
    raw = to_raw_strokes(rec["points"].numpy(), mean, std)
    attn, clean_prompt = _teacher_force_attention(sampler, raw, rec["prompt"])
    primer_raw, primer_text = _extract_clean_primer_from_strokes(raw, clean_prompt, attention=attn)
    return primer_raw, primer_text, {"source": "cache", "line_id": rec["line_id"], "primer_points": len(primer_raw), "primer_text": primer_text}


def normalize_baseline_and_slant(strokes_raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Level linear baseline slope and normalize vertical stroke slant in cumulative coordinates."""
    xy = np.asarray(strokes_raw[:, :2], dtype=np.float64).cumsum(0)
    eos = np.asarray(strokes_raw[:, 2], dtype=np.float64)
    n = len(xy)

    baseline_deg = 0.0
    if n >= 8 and float(np.var(xy[:, 0])) > 1e-6:
        slope = float(np.polyfit(xy[:, 0], xy[:, 1], 1)[0])
        theta = math.atan(slope)
        max_rad = math.radians(15.0)
        theta = max(-max_rad, min(max_rad, theta))
        baseline_deg = float(math.degrees(theta))
        c, s = math.cos(-theta), math.sin(-theta)
        origin = xy[0].copy()
        shifted = xy - origin
        rot_x = shifted[:, 0] * c - shifted[:, 1] * s
        rot_y = shifted[:, 0] * s + shifted[:, 1] * c
        xy = np.stack([rot_x, rot_y], axis=-1) + origin

    # Estimate vertical stroke shear (dx/dy on non-lift segments with substantial vertical motion)
    slant_ratio = 0.0
    if n >= 8:
        deltas = np.diff(xy, axis=0)
        pen_down = eos[:-1] < 0.5
        abs_dy = np.abs(deltas[:, 1])
        med_dy = float(np.median(abs_dy[pen_down])) if pen_down.any() else 0.0
        vert_mask = pen_down & (abs_dy > max(1e-3, 0.35 * med_dy)) & (np.abs(deltas[:, 0]) < 1.5 * abs_dy)
        if int(vert_mask.sum()) >= 4:
            ratios = deltas[vert_mask, 0] / np.where(deltas[vert_mask, 1] != 0, deltas[vert_mask, 1], 1e-6)
            slant_ratio = float(np.clip(statistics.median(ratios.tolist()), -0.45, 0.45))
            y_mid = float(np.median(xy[:, 1]))
            xy[:, 0] = xy[:, 0] - slant_ratio * (xy[:, 1] - y_mid)

    out_deltas = np.zeros_like(strokes_raw, dtype=np.float64)
    out_deltas[0, :2] = xy[0]
    if n > 1:
        out_deltas[1:, :2] = np.diff(xy, axis=0)
    out_deltas[:, 2] = eos
    return out_deltas, {"baseline_deg": baseline_deg, "slant_ratio": slant_ratio}


def layout_and_render_page(
    normalized_lines: list[np.ndarray],
    out_png: Path,
    out_svg: Path,
    margin: int = 56,
    target_line_height_px: float = 72.0,
    line_spacing_px: float = 96.0,
    stroke_width_px: float = 2.6,
):
    """Composite normalized lines at consistent scale into page.png and vector page.svg."""
    line_xys = []
    heights = []
    for arr in normalized_lines:
        xy = arr[:, :2].cumsum(0)
        xmin, ymin = float(xy[:, 0].min()), float(xy[:, 1].min())
        xmax, ymax = float(xy[:, 0].max()), float(xy[:, 1].max())
        heights.append(max(20.0, ymax - ymin))
        line_xys.append((xy, arr[:, 2], xmin, ymin, xmax, ymax))

    ref_h = float(statistics.median(heights)) if heights else 60.0
    scale = target_line_height_px / max(1e-3, ref_h)

    scaled_widths = [(xmax - xmin) * scale for _, _, xmin, _, xmax, _ in line_xys]
    page_w = max(640, int(math.ceil(max(scaled_widths, default=500.0) + 2 * margin)))
    page_h = max(240, int(math.ceil(2 * margin + max(1, len(line_xys) - 1) * line_spacing_px + target_line_height_px)))

    ss = 2
    img = Image.new("L", (page_w * ss, page_h * ss), 255)
    draw = ImageDraw.Draw(img)
    dwg = svgwrite.Drawing(str(out_svg), size=(f"{page_w}px", f"{page_h}px"))
    dwg.add(dwg.rect(insert=(0, 0), size=(page_w, page_h), fill="white"))

    lw_ss = max(1, int(round(stroke_width_px * ss)))
    r_ss = max(1, lw_ss // 2)

    for idx, (xy, eos, xmin, ymin, xmax, ymax) in enumerate(line_xys):
        y_center_line = margin + idx * line_spacing_px + target_line_height_px * 0.5
        y_mid_raw = 0.5 * (ymin + ymax)
        px = (xy[:, 0] - xmin) * scale + margin
        py = (xy[:, 1] - y_mid_raw) * scale + y_center_line
        pts = np.stack([px, py], axis=-1)

        split_idx = np.flatnonzero(eos > 0.5) + 1
        for seg in np.split(pts, split_idx):
            if len(seg) == 0:
                continue
            seg_ss = seg * ss
            if len(seg_ss) == 1:
                cx, cy = float(seg_ss[0, 0]), float(seg_ss[0, 1])
                draw.ellipse([cx - r_ss, cy - r_ss, cx + r_ss, cy + r_ss], fill=0)
                dwg.add(dwg.circle(center=(round(float(seg[0, 0]), 2), round(float(seg[0, 1]), 2)), r=round(stroke_width_px * 0.5, 2), fill="black"))
            else:
                coords_ss = [(float(x), float(y)) for x, y in seg_ss]
                draw.line(coords_ss, fill=0, width=lw_ss, joint="curve")
                for cx, cy in (coords_ss[0], coords_ss[-1]):
                    draw.ellipse([cx - r_ss * 0.6, cy - r_ss * 0.6, cx + r_ss * 0.6, cy + r_ss * 0.6], fill=0)
                d_str = "M " + " L ".join(f"{float(x):.2f},{float(y):.2f}" for x, y in seg)
                dwg.add(dwg.path(d=d_str, fill="none", stroke="black", stroke_width=stroke_width_px, stroke_linecap="round", stroke_linejoin="round"))

    img = img.resize((page_w, page_h), Image.Resampling.LANCZOS).convert("RGB")
    img.save(out_png)
    dwg.save()
    return {"page_width_px": page_w, "page_height_px": page_h, "scale": float(scale)}


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path)
    src.add_argument("--epoch46", type=Path)
    txt_grp = p.add_mutually_exclusive_group(required=True)
    txt_grp.add_argument("--text", type=str)
    txt_grp.add_argument("--text-file", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--bias", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--wrap-min", type=int, default=40)
    p.add_argument("--wrap-max", type=int, default=45)
    p.add_argument("--margin", type=int, default=56)
    p.add_argument("--primer-cache", type=Path, default=None)
    p.add_argument("--primer-line-id", type=str, default=None)
    p.add_argument("--max-retries", type=int, default=3, help="Zero-oracle retry attempts on non-terminating or attention-stalled lines")
    args = p.parse_args()

    assert 40 <= args.wrap_max <= 60, f"--wrap-max should be in [40, 60], got {args.wrap_max}"
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
    raw_text = args.text if args.text is not None else args.text_file.read_text()
    wrapped_lines = wrap_paragraphs(raw_text, width=args.wrap_max)
    assert wrapped_lines, "Input text produced zero non-empty lines"

    if args.checkpoint is not None:
        sampler = GravesSampler.from_checkpoint(args.checkpoint, device="cpu")
        model_label = f"checkpoint:{args.checkpoint.name}"
    else:
        sampler = GravesSampler.from_epoch46(args.epoch46, device="cpu")
        model_label = "epoch46"

    # Map every wrapped line to model charset and record all substitutions
    mapped_lines = []
    all_mappings = []
    for line_idx, raw_line in enumerate(wrapped_lines):
        clean_line, mlist = map_to_charset(raw_line, sampler.charset)
        mapped_lines.append(clean_line)
        for item in mlist:
            all_mappings.append({"line_index": line_idx, "raw_line": raw_line, **item})

    primer_raw = None
    primer_text = None
    primer_meta = {"source": "unprimed_line1"}

    if args.primer_cache is not None:
        primer_raw, primer_text, primer_meta = select_cache_primer(sampler, args.primer_cache, args.primer_line_id)

    generated_lines = []
    line_records = []
    for idx, clean_line in enumerate(mapped_lines):
        line_seed = args.seed + idx
        best_candidate = None
        attempts_used = 0
        for attempt in range(1 + max(0, args.max_retries)):
            attempts_used = attempt + 1
            attempt_seed = line_seed + attempt * 997
            if primer_raw is None:
                cand = sampler.sample(clean_line, bias=args.bias, seed=attempt_seed, pen_mode="bernoulli")
            else:
                cand = sampler.sample(
                    clean_line, bias=args.bias, seed=attempt_seed, pen_mode="bernoulli",
                    primer_raw=primer_raw, primer_text=primer_text,
                )
            stall_run = _max_attention_stall(cand["attention"])
            score = (
                1 if cand["metrics"]["stopped_cleanly"] else 0,
                float(cand["metrics"].get("kappa_final_active_over_len", 0.0)),
                -stall_run,
            )
            if best_candidate is None or score > best_candidate[0]:
                best_candidate = (score, cand, attempt_seed, stall_run)
            if cand["metrics"]["stopped_cleanly"] and stall_run < 85:
                break

        _, sampled, chosen_seed, stall_run = best_candidate
        if primer_raw is None:
            primer_raw, primer_text = _extract_clean_primer_from_strokes(
                sampled["strokes_raw"], clean_line, attention=sampled["attention"]
            )
            primer_meta.update({"primer_points": len(primer_raw), "primer_text": primer_text})

        norm_strokes, norm_meta = normalize_baseline_and_slant(sampled["strokes_raw"])
        generated_lines.append(norm_strokes)
        line_records.append({
            "line_index": idx,
            "wrapped_raw": wrapped_lines[idx],
            "mapped_text": clean_line,
            "seed": chosen_seed,
            "attempts_used": attempts_used,
            "max_stall_run": stall_run,
            "metrics": sampled["metrics"],
            "normalization": norm_meta,
        })

    page_png = out / "page.png"
    page_svg = out / "page.svg"
    layout_info = layout_and_render_page(generated_lines, page_png, page_svg, margin=args.margin)

    meta = {
        "model": model_label,
        "bias": args.bias,
        "seed": args.seed,
        "wrap_width": args.wrap_max,
        "num_lines": len(line_records),
        "primer": primer_meta,
        "charset_substitutions": all_mappings,
        "layout": layout_info,
        "lines": line_records,
    }
    (out / "generation_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    hashes = {}
    for f in sorted(out.iterdir()):
        if f.is_file() and f.name != "manifest.json":
            hashes[f.name] = sha256_file(f)
    (out / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(json.dumps({
        "event": "generate_complete",
        "num_lines": len(line_records),
        "substitutions": len(all_mappings),
        "page_png": str(page_png),
        "page_svg": str(page_svg),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
