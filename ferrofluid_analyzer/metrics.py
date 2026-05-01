import cv2
import numpy as np
import math


def contour_metrics(contour, frame_idx, time_s, component_id, track_id, mm_per_px=0.0):
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    M = cv2.moments(contour)
    cx = M["m10"] / M["m00"] if abs(M["m00"]) > 1e-9 else np.nan
    cy = M["m01"] / M["m00"] if abs(M["m00"]) > 1e-9 else np.nan
    x, y, w, h = cv2.boundingRect(contour)
    eq_diameter = math.sqrt(4 * area / math.pi) if area > 0 else 0.0
    circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter > 1e-9 else 0.0
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 1e-9 else 0.0
    extent = area / (w * h) if w * h > 0 else 0.0

    major = minor = angle = aspect_ratio = eccentricity = ellipticity = np.nan
    if len(contour) >= 5:
        (_, _), (d1, d2), angle = cv2.fitEllipse(contour)
        major = float(max(d1, d2)); minor = float(min(d1, d2))
        aspect_ratio = major / minor if minor > 1e-9 else np.nan
        eccentricity = math.sqrt(max(0, 1 - (minor / major) ** 2)) if major > 1e-9 else np.nan
        ellipse_area = math.pi * (major / 2) * (minor / 2)
        ellipticity = area / ellipse_area if ellipse_area > 1e-9 else np.nan
    else:
        aspect_ratio = max(w, h) / max(1, min(w, h))

    scale2 = mm_per_px ** 2 if mm_per_px > 0 else np.nan
    scale1 = mm_per_px if mm_per_px > 0 else np.nan
    # 俯视图无法直接得到三维体积。这里默认输出投影面积；等效球体体积仅作为近似列。
    equiv_sphere_volume_mm3 = (math.pi / 6) * (eq_diameter * scale1) ** 3 if mm_per_px > 0 else np.nan

    return {
        "frame": int(frame_idx),
        "time_s": round(float(time_s), 2),
        "component_id_in_frame": int(component_id),
        "track_id": int(track_id) if track_id is not None else -1,
        "centroid_x_px": round(float(cx), 3) if not np.isnan(cx) else np.nan,
        "centroid_y_px": round(float(cy), 3) if not np.isnan(cy) else np.nan,
        "area_px2": round(area, 3),
        "area_mm2": round(area * scale2, 6) if mm_per_px > 0 else np.nan,
        "perimeter_px": round(perimeter, 3),
        "perimeter_mm": round(perimeter * scale1, 6) if mm_per_px > 0 else np.nan,
        "equiv_diameter_px": round(eq_diameter, 3),
        "equiv_diameter_mm": round(eq_diameter * scale1, 6) if mm_per_px > 0 else np.nan,
        "major_axis_px": round(float(major), 3) if not np.isnan(major) else np.nan,
        "minor_axis_px": round(float(minor), 3) if not np.isnan(minor) else np.nan,
        "aspect_ratio": round(float(aspect_ratio), 6) if not np.isnan(aspect_ratio) else np.nan,
        "circularity": round(float(circularity), 6),
        "solidity": round(float(solidity), 6),
        "extent": round(float(extent), 6),
        "eccentricity": round(float(eccentricity), 6) if not np.isnan(eccentricity) else np.nan,
        "ellipticity_area_ratio": round(float(ellipticity), 6) if not np.isnan(ellipticity) else np.nan,
        "orientation_deg": round(float(angle), 3) if not np.isnan(angle) else np.nan,
        "bbox_x_px": int(x), "bbox_y_px": int(y), "bbox_w_px": int(w), "bbox_h_px": int(h),
        "equiv_sphere_volume_mm3_approx": round(equiv_sphere_volume_mm3, 6) if mm_per_px > 0 else np.nan,
        "split_from_track_ids": "",
        "merged_from_track_ids": "",
        "centroid_speed_px_s": np.nan,
        "centroid_speed_mm_s": np.nan,
        "flow_mean_speed_px_s": np.nan,
        "flow_median_speed_px_s": np.nan,
        "flow_p90_speed_px_s": np.nan,
        "flow_mean_speed_mm_s": np.nan,
        "flow_mean_vx_px_s": np.nan,
        "flow_mean_vy_px_s": np.nan,
    }
