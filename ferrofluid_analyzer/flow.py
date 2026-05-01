import cv2
import numpy as np


def dense_flow(prev_gray, gray):
    return cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                        pyr_scale=0.5, levels=3, winsize=21,
                                        iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


def flow_stats_for_mask(flow, mask, fps, mm_per_px=0.0):
    ys, xs = np.where(mask > 0)
    if len(xs) < 5:
        return {}
    vec = flow[ys, xs, :] * fps
    mag = np.linalg.norm(vec, axis=1)
    d = {
        "flow_mean_speed_px_s": float(np.mean(mag)),
        "flow_median_speed_px_s": float(np.median(mag)),
        "flow_p90_speed_px_s": float(np.percentile(mag, 90)),
        "flow_mean_vx_px_s": float(np.mean(vec[:, 0])),
        "flow_mean_vy_px_s": float(np.mean(vec[:, 1])),
    }
    if mm_per_px > 0:
        d["flow_mean_speed_mm_s"] = d["flow_mean_speed_px_s"] * mm_per_px
    return d


def draw_flow_arrows(frame, flow, mask, fps, grid=24, min_mag_px_s=3.0, arrow_scale=1.0, global_vmax=None):
    out = frame.copy()
    h, w = mask.shape[:2]
    if global_vmax is None or global_vmax <= 0:
        mag = np.linalg.norm(flow[..., :2] * fps, axis=2)
        valid = mag[mask > 0]
        global_vmax = float(np.percentile(valid, 95)) if valid.size else 1.0
    global_vmax = max(global_vmax, 1e-6)
    for y in range(grid // 2, h, grid):
        for x in range(grid // 2, w, grid):
            roi = mask[max(0, y-grid//3):min(h, y+grid//3+1), max(0, x-grid//3):min(w, x+grid//3+1)]
            if roi.size == 0 or np.mean(roi > 0) < 0.2:
                continue
            vx, vy = flow[y, x] * fps
            mag = float((vx * vx + vy * vy) ** 0.5)
            if mag < min_mag_px_s:
                continue
            norm = min(1.0, mag / global_vmax)
            # blue->cyan->yellow->red colormap via OpenCV COLORMAP_JET
            color = cv2.applyColorMap(np.array([[int(norm * 255)]], dtype=np.uint8), cv2.COLORMAP_JET)[0, 0].tolist()
            length = np.clip((mag / global_vmax) * grid * 1.4 * arrow_scale, grid * 0.25, grid * 1.8)
            ux, uy = vx / max(mag, 1e-6), vy / max(mag, 1e-6)
            p1 = (int(x), int(y)); p2 = (int(x + ux * length), int(y + uy * length))
            cv2.arrowedLine(out, p1, p2, color, 2, tipLength=0.35)
    return out
