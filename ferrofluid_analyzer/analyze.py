import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import ProcessingConfig
from .preprocess import apply_crop_zoom, adjust_display, to_binary
from .metrics import contour_metrics
from .tracking import CentroidTracker
from .flow import dense_flow, flow_stats_for_mask, draw_flow_arrows

OVERLAY_COLORS = {
    "orange": (0, 140, 255),
    "blue": (255, 120, 0),
}


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def find_droplet_contours(binary, cfg):
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = []
    for c in contours:
        area = cv2.contourArea(c)
        if cfg.min_area_px <= area <= cfg.max_area_px:
            kept.append(c)
    kept = sorted(kept, key=lambda c: cv2.boundingRect(c)[0])
    return kept


def contour_to_mask(contour, shape):
    m = np.zeros(shape[:2], dtype=np.uint8)
    cv2.drawContours(m, [contour], -1, 255, thickness=-1)
    return m


def detect_split_merge(detections, prev_track_masks):
    # 基于相邻帧掩膜重叠的简单事件标记：一个当前液滴重叠多个前序 track -> merge；多个当前液滴重叠同一前序 track -> split
    curr_to_prev = []
    prev_to_curr = {}
    for i, det in enumerate(detections):
        overlapped = []
        m = det.get("mask")
        if m is None:
            curr_to_prev.append([]); continue
        for tid, pm in prev_track_masks.items():
            if pm is None or pm.shape != m.shape:
                continue
            inter = np.count_nonzero((m > 0) & (pm > 0))
            if inter > 10:
                overlapped.append(tid)
                prev_to_curr.setdefault(tid, []).append(i)
        curr_to_prev.append(overlapped)
    for i, prevs in enumerate(curr_to_prev):
        if len(prevs) >= 2:
            detections[i]["merged_from"] = sorted(prevs)
    for tid, currs in prev_to_curr.items():
        if len(currs) >= 2:
            for i in currs:
                detections[i].setdefault("split_from", set()).add(tid)
    for det in detections:
        if isinstance(det.get("split_from"), set):
            det["split_from"] = sorted(det["split_from"])
    return detections


def draw_overlay(frame, contours, detections, color):
    out = frame.copy()
    cv2.drawContours(out, contours, -1, color, 2)
    for det in detections:
        tid = det.get("track_id", -1)
        cx, cy = det["centroid"]
        cv2.circle(out, (int(cx), int(cy)), 4, color, -1)
        cv2.putText(out, f"ID {tid}", (int(cx) + 6, int(cy) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return out


def add_centroid_speeds(df, fps, frame_step, mm_per_px):
    if df.empty:
        return df
    df = df.sort_values(["track_id", "frame"]).copy()
    for tid, g in df.groupby("track_id"):
        idx = g.index.to_list()
        x = g["centroid_x_px"].to_numpy(float); y = g["centroid_y_px"].to_numpy(float)
        t = g["time_s"].to_numpy(float)
        sp = np.full(len(g), np.nan)
        for i in range(1, len(g)):
            dt = t[i] - t[i-1]
            if dt > 1e-9:
                sp[i] = np.hypot(x[i]-x[i-1], y[i]-y[i-1]) / dt
        df.loc[idx, "centroid_speed_px_s"] = sp
        if mm_per_px > 0:
            df.loc[idx, "centroid_speed_mm_s"] = sp * mm_per_px
    return df


def plot_results(df, out_dir):
    if df.empty:
        return
    ensure_dir(out_dir)
    # droplet count vs time
    count = df.groupby("time_s")["component_id_in_frame"].count().reset_index(name="droplet_count")
    plt.figure(figsize=(8, 4.5))
    plt.plot(count["time_s"], count["droplet_count"], marker="o")
    plt.xlabel("Time (s)"); plt.ylabel("Droplet count"); plt.tight_layout()
    plt.savefig(Path(out_dir) / "plot_droplet_count.png", dpi=200); plt.close()

    for col, ylabel, fname in [
        ("area_mm2" if df["area_mm2"].notna().any() else "area_px2", "Area", "plot_area_by_track.png"),
        ("equiv_diameter_mm" if df["equiv_diameter_mm"].notna().any() else "equiv_diameter_px", "Equivalent diameter", "plot_equiv_diameter_by_track.png"),
        ("aspect_ratio", "Aspect ratio", "plot_aspect_ratio_by_track.png"),
        ("centroid_speed_mm_s" if df["centroid_speed_mm_s"].notna().any() else "centroid_speed_px_s", "Centroid speed", "plot_centroid_speed_by_track.png"),
        ("flow_mean_speed_mm_s" if df["flow_mean_speed_mm_s"].notna().any() else "flow_mean_speed_px_s", "Mean optical-flow speed", "plot_flow_speed_by_track.png"),
    ]:
        if col not in df.columns or not df[col].notna().any():
            continue
        plt.figure(figsize=(8, 4.5))
        for tid, g in df.groupby("track_id"):
            plt.plot(g["time_s"], g[col], marker=".", label=f"ID {tid}")
        plt.xlabel("Time (s)"); plt.ylabel(ylabel); plt.legend(fontsize=8, ncol=2); plt.tight_layout()
        plt.savefig(Path(out_dir) / fname, dpi=200); plt.close()


def analyze_video(cfg: ProcessingConfig, progress_callback=None):
    ensure_dir(cfg.output_dir)
    frame_dir = Path(cfg.output_dir) / "frames"
    overlay_dir = Path(cfg.output_dir) / "overlay_frames"
    if cfg.export_frames:
        ensure_dir(frame_dir); ensure_dir(overlay_dir)

    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {cfg.video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_step = max(1, int(cfg.frame_step))

    tracker = CentroidTracker(max_distance_px=100 * max(1, cfg.zoom), max_missing=3)
    rows = []
    prev_gray = None
    prev_track_masks = {}
    overlay_writer = None
    flow_writer = None
    first_size = None
    overlay_color = OVERLAY_COLORS.get(cfg.overlay_color, OVERLAY_COLORS["orange"])

    frame_idx = -1
    processed = 0
    # 第一遍即时输出；箭头颜色尺度用运行时的95分位估计，保证同一视频内部尽量稳定
    flow_vmax_ema = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % frame_step != 0:
            continue
        time_s = frame_idx / fps
        frame = apply_crop_zoom(frame, cfg)
        frame = adjust_display(frame, cfg)
        binary = to_binary(frame, cfg)
        contours = find_droplet_contours(binary, cfg)
        detections = []
        for i, c in enumerate(contours, start=1):
            M = cv2.moments(c)
            if abs(M["m00"]) < 1e-9:
                continue
            cx = M["m10"] / M["m00"]; cy = M["m01"] / M["m00"]
            mask = contour_to_mask(c, frame.shape)
            detections.append({"component_id": i, "contour": c, "centroid": (cx, cy), "mask": mask})
        detections = detect_split_merge(detections, prev_track_masks)
        detections = tracker.update(detections)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = None
        if cfg.enable_optical_flow and prev_gray is not None and prev_gray.shape == gray.shape:
            flow = dense_flow(prev_gray, gray)
            mag = np.linalg.norm(flow * fps, axis=2)
            valid = mag[binary > 0]
            if valid.size:
                v95 = float(np.percentile(valid, 95))
                flow_vmax_ema = v95 if flow_vmax_ema is None else 0.9 * flow_vmax_ema + 0.1 * v95
        for det in detections:
            met = contour_metrics(det["contour"], frame_idx, time_s, det["component_id"], det.get("track_id"), cfg.mm_per_px)
            if det.get("split_from"):
                met["split_from_track_ids"] = ";".join(map(str, det["split_from"]))
            if det.get("merged_from"):
                met["merged_from_track_ids"] = ";".join(map(str, det["merged_from"]))
            if flow is not None:
                fs = flow_stats_for_mask(flow, det["mask"], fps / frame_step, cfg.mm_per_px)
                for k, v in fs.items():
                    met[k] = round(float(v), 6)
            rows.append(met)

        overlay = draw_overlay(frame, contours, detections, overlay_color)
        flow_vis = overlay.copy()
        if flow is not None:
            flow_vis = draw_flow_arrows(overlay, flow, binary, fps / frame_step,
                                        grid=max(8, int(cfg.optical_flow_grid_px)),
                                        min_mag_px_s=float(cfg.optical_flow_min_mag_px),
                                        arrow_scale=float(cfg.optical_flow_arrow_scale),
                                        global_vmax=flow_vmax_ema)
        if first_size is None:
            first_size = (overlay.shape[1], overlay.shape[0])
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_fps = max(1.0, fps / frame_step)
            overlay_writer = cv2.VideoWriter(str(Path(cfg.output_dir) / "overlay_contours.mp4"), fourcc, out_fps, first_size)
            flow_writer = cv2.VideoWriter(str(Path(cfg.output_dir) / "overlay_flow_vectors.mp4"), fourcc, out_fps, first_size)
        overlay_writer.write(overlay)
        flow_writer.write(flow_vis)
        if cfg.export_frames:
            cv2.imwrite(str(frame_dir / f"frame_{frame_idx:06d}.png"), frame)
            cv2.imwrite(str(overlay_dir / f"overlay_{frame_idx:06d}.png"), overlay)
        prev_gray = gray
        prev_track_masks = {d["track_id"]: d.get("mask") for d in detections if d.get("track_id") is not None}
        processed += 1
        if progress_callback:
            progress_callback(frame_idx, total, processed)
    cap.release()
    if overlay_writer: overlay_writer.release()
    if flow_writer: flow_writer.release()

    df = pd.DataFrame(rows)
    df = add_centroid_speeds(df, fps, frame_step, cfg.mm_per_px)
    csv_path = Path(cfg.output_dir) / "droplet_measurements.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    plot_results(df, cfg.output_dir)
    cfg.save(Path(cfg.output_dir) / "analysis_config.json")
    return {
        "csv": str(csv_path),
        "overlay_video": str(Path(cfg.output_dir) / "overlay_contours.mp4"),
        "flow_video": str(Path(cfg.output_dir) / "overlay_flow_vectors.mp4"),
        "output_dir": str(Path(cfg.output_dir)),
        "rows": len(df),
    }
