import cv2
import numpy as np


def rotate_bound(image, angle_deg):
    if abs(angle_deg) < 1e-9:
        return image
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(M[0, 0]); sin = abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def apply_crop_zoom(frame, cfg):
    frame = rotate_bound(frame, cfg.rotation_deg)
    h, w = frame.shape[:2]
    x = max(0, int(cfg.crop_x)); y = max(0, int(cfg.crop_y))
    cw = int(cfg.crop_w) if cfg.crop_w else w - x
    ch = int(cfg.crop_h) if cfg.crop_h else h - y
    x2 = min(w, x + max(1, cw)); y2 = min(h, y + max(1, ch))
    frame = frame[y:y2, x:x2]
    if cfg.zoom and abs(cfg.zoom - 1.0) > 1e-6:
        frame = cv2.resize(frame, None, fx=cfg.zoom, fy=cfg.zoom, interpolation=cv2.INTER_LINEAR)
    return frame


def adjust_display(frame, cfg):
    # contrast/exposure-like brightness adjustment
    img = frame.astype(np.float32) * float(cfg.contrast) + float(cfg.brightness)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if cfg.gamma and abs(cfg.gamma - 1.0) > 1e-6:
        inv_gamma = 1.0 / max(float(cfg.gamma), 1e-6)
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
        img = cv2.LUT(img, table)
    return img


def to_binary(frame_bgr, cfg):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    k = int(cfg.blur_ksize)
    if k > 1:
        if k % 2 == 0:
            k += 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    method = cfg.threshold_method.lower()
    if method == "adaptive":
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV if cfg.invert_binary else cv2.THRESH_BINARY,
                                       51, 2)
    elif method == "manual":
        th_type = cv2.THRESH_BINARY_INV if cfg.invert_binary else cv2.THRESH_BINARY
        _, binary = cv2.threshold(gray, int(cfg.threshold_value), 255, th_type)
    else:
        th_type = cv2.THRESH_BINARY_INV if cfg.invert_binary else cv2.THRESH_BINARY
        _, binary = cv2.threshold(gray, 0, 255, th_type + cv2.THRESH_OTSU)
    if cfg.morph_open > 0:
        k = np.ones((2 * int(cfg.morph_open) + 1, 2 * int(cfg.morph_open) + 1), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    if cfg.morph_close > 0:
        k = np.ones((2 * int(cfg.morph_close) + 1, 2 * int(cfg.morph_close) + 1), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    return binary
