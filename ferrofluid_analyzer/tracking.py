import numpy as np
try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None

class CentroidTracker:
    def __init__(self, max_distance_px=80, max_missing=5):
        self.next_id = 1
        self.tracks = {}
        self.max_distance_px = max_distance_px
        self.max_missing = max_missing

    def update(self, detections):
        # detections: list of dict with centroid tuple and mask
        for t in self.tracks.values():
            t["missing"] += 1
        if not self.tracks:
            for det in detections:
                det["track_id"] = self._new_track(det)
            return detections
        track_ids = list(self.tracks.keys())
        track_centers = np.array([self.tracks[i]["centroid"] for i in track_ids], dtype=float)
        det_centers = np.array([d["centroid"] for d in detections], dtype=float) if detections else np.empty((0, 2))
        if len(detections) == 0:
            self._cleanup()
            return detections
        D = np.linalg.norm(track_centers[:, None, :] - det_centers[None, :, :], axis=2)
        assignments = []
        used_tracks, used_dets = set(), set()
        if linear_sum_assignment is not None:
            rows, cols = linear_sum_assignment(D)
            for r, c in zip(rows, cols):
                if D[r, c] <= self.max_distance_px:
                    assignments.append((r, c)); used_tracks.add(r); used_dets.add(c)
        else:
            while True:
                r, c = np.unravel_index(np.argmin(D), D.shape)
                if not np.isfinite(D[r, c]) or D[r, c] > self.max_distance_px:
                    break
                assignments.append((r, c)); used_tracks.add(r); used_dets.add(c)
                D[r, :] = np.inf; D[:, c] = np.inf
        for r, c in assignments:
            tid = track_ids[r]
            detections[c]["track_id"] = tid
            self.tracks[tid].update({"centroid": detections[c]["centroid"], "missing": 0, "mask": detections[c].get("mask")})
        for c, det in enumerate(detections):
            if c not in used_dets:
                det["track_id"] = self._new_track(det)
        self._cleanup()
        return detections

    def _new_track(self, det):
        tid = self.next_id
        self.next_id += 1
        self.tracks[tid] = {"centroid": det["centroid"], "missing": 0, "mask": det.get("mask")}
        return tid

    def _cleanup(self):
        old = [tid for tid, tr in self.tracks.items() if tr["missing"] > self.max_missing]
        for tid in old:
            self.tracks.pop(tid, None)
