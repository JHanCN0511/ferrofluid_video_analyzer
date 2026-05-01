import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
import cv2
from PIL import Image, ImageTk
import numpy as np

from .config import ProcessingConfig
from .preprocess import apply_crop_zoom, adjust_display, to_binary
from .analyze import find_droplet_contours, analyze_video


class AnalyzerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Ferrofluid Video Analyzer / 磁流体视频分析")
        self.geometry("1280x820")
        self.cfg = ProcessingConfig()
        self.cap = None
        self.frame = None
        self.preview_imgtk = None
        self.scale_points = []
        self._build_ui()

    def _build_ui(self):
        left = ttk.Frame(self, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(self, padding=8)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Button(left, text="1. 导入视频", command=self.open_video).pack(fill=tk.X, pady=3)
        ttk.Button(left, text="选择输出文件夹", command=self.choose_output).pack(fill=tk.X, pady=3)
        self.video_label = ttk.Label(left, text="未导入视频", wraplength=260)
        self.video_label.pack(fill=tk.X, pady=3)

        self.vars = {}
        for name, label, default in [
            ("rotation_deg", "旋转角度/找平(°)", 0.0),
            ("crop_x", "裁切 x", 0), ("crop_y", "裁切 y", 0),
            ("crop_w", "裁切宽 0=自动", 0), ("crop_h", "裁切高 0=自动", 0),
            ("zoom", "放大倍率", 1.0),
            ("brightness", "亮度/曝光", 0.0), ("contrast", "对比度", 1.0), ("gamma", "Gamma", 1.0),
            ("blur_ksize", "高斯模糊核", 3),
            ("threshold_value", "手动阈值", 120),
            ("morph_open", "开运算", 1), ("morph_close", "闭运算", 2),
            ("min_area_px", "最小面积(px²)", 50),
            ("frame_step", "分析帧间隔", 1),
            ("known_scale_length_mm", "比例尺真实长度(mm)", 10.0),
            ("optical_flow_grid_px", "矢量箭头网格(px)", 24),
            ("optical_flow_arrow_scale", "箭头缩放", 1.0),
        ]:
            self._entry(left, name, label, default)

        self.threshold_method = tk.StringVar(value="otsu")
        ttk.Label(left, text="阈值方法").pack(anchor="w")
        ttk.Combobox(left, textvariable=self.threshold_method, values=["otsu", "manual", "adaptive"], state="readonly").pack(fill=tk.X)

        self.overlay_color = tk.StringVar(value="orange")
        ttk.Label(left, text="轮廓颜色").pack(anchor="w")
        ttk.Combobox(left, textvariable=self.overlay_color, values=["orange", "blue"], state="readonly").pack(fill=tk.X)

        self.export_frames = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="同时导出静态帧（通常不建议）", variable=self.export_frames).pack(anchor="w", pady=3)
        self.enable_flow = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="计算光流速度场", variable=self.enable_flow).pack(anchor="w", pady=3)

        ttk.Button(left, text="刷新预览", command=self.update_preview).pack(fill=tk.X, pady=5)
        ttk.Button(left, text="ImageJ式比例尺：点击两点", command=self.start_scale_calibration).pack(fill=tk.X, pady=3)
        self.scale_label = ttk.Label(left, text="当前尺度：未设置，输出仅为像素单位", wraplength=260)
        self.scale_label.pack(fill=tk.X, pady=3)
        ttk.Button(left, text="开始完整分析", command=self.run_analysis_thread).pack(fill=tk.X, pady=8)
        self.progress = ttk.Label(left, text="等待分析")
        self.progress.pack(fill=tk.X, pady=3)

        self.canvas = tk.Canvas(right, background="black")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        hint = "预览说明：绿色网格/中线用于找平；红色为阈值识别出的磁流体轮廓；点击两点可标定比例尺。"
        ttk.Label(right, text=hint).pack(anchor="w")

    def _entry(self, parent, name, label, default):
        ttk.Label(parent, text=label).pack(anchor="w")
        var = tk.StringVar(value=str(default))
        ent = ttk.Entry(parent, textvariable=var)
        ent.pack(fill=tk.X, pady=1)
        self.vars[name] = var

    def sync_cfg_from_ui(self):
        for k, v in self.vars.items():
            old = getattr(self.cfg, k)
            try:
                val = float(v.get()) if isinstance(old, float) else int(float(v.get()))
            except Exception:
                val = old
            setattr(self.cfg, k, val)
        self.cfg.threshold_method = self.threshold_method.get()
        self.cfg.overlay_color = self.overlay_color.get()
        self.cfg.export_frames = bool(self.export_frames.get())
        self.cfg.enable_optical_flow = bool(self.enable_flow.get())

    def open_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
        if not path:
            return
        self.cfg.video_path = path
        if not self.cfg.output_dir or self.cfg.output_dir == "output":
            self.cfg.output_dir = str(Path(path).with_suffix("").parent / (Path(path).stem + "_analysis"))
        self.cap = cv2.VideoCapture(path)
        ok, frame = self.cap.read()
        if not ok:
            messagebox.showerror("错误", "无法读取视频第一帧")
            return
        self.frame = frame
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_label.config(text=f"{Path(path).name}\nFPS={fps:.3f}, 帧数={n}, 尺寸={frame.shape[1]}×{frame.shape[0]}")
        self.update_preview()

    def choose_output(self):
        path = filedialog.askdirectory()
        if path:
            self.cfg.output_dir = path

    def processed_preview(self):
        self.sync_cfg_from_ui()
        if self.frame is None:
            return None, None, None
        frame = apply_crop_zoom(self.frame.copy(), self.cfg)
        frame = adjust_display(frame, self.cfg)
        binary = to_binary(frame, self.cfg)
        contours = find_droplet_contours(binary, self.cfg)
        overlay = frame.copy()
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
        h, w = overlay.shape[:2]
        for x in range(0, w, 100):
            cv2.line(overlay, (x, 0), (x, h), (0, 160, 0), 1)
        for y in range(0, h, 100):
            cv2.line(overlay, (0, y), (w, y), (0, 160, 0), 1)
        cv2.line(overlay, (0, h//2), (w, h//2), (0, 255, 0), 2)
        cv2.line(overlay, (w//2, 0), (w//2, h), (0, 255, 0), 2)
        return overlay, binary, contours

    def update_preview(self):
        overlay, _, contours = self.processed_preview()
        if overlay is None:
            return
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        cw = max(400, self.canvas.winfo_width()); ch = max(300, self.canvas.winfo_height())
        img.thumbnail((cw, ch), Image.LANCZOS)
        self.preview_imgtk = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(cw//2, ch//2, image=self.preview_imgtk, anchor="center")
        self.canvas.create_text(10, 10, anchor="nw", fill="white", text=f"识别轮廓数: {len(contours)}")

    def start_scale_calibration(self):
        self.scale_points = []
        messagebox.showinfo("比例尺标定", "请在预览图中依次点击比例尺的两个端点，然后输入该比例尺真实长度。")

    def on_canvas_click(self, event):
        if self.frame is None:
            return
        if len(self.scale_points) < 2:
            self.scale_points.append((event.x, event.y))
            self.canvas.create_oval(event.x-4, event.y-4, event.x+4, event.y+4, fill="yellow")
            if len(self.scale_points) == 2:
                p1, p2 = self.scale_points
                px = ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) ** 0.5
                try:
                    known = float(self.vars["known_scale_length_mm"].get())
                except Exception:
                    known = 10.0
                # 注意：这里基于当前画布显示尺寸估算，推荐在未缩放预览或输出后检查；严谨标定可在后续版本加入原图坐标映射。
                if px > 1 and known > 0:
                    self.cfg.mm_per_px = known / px
                    self.scale_label.config(text=f"当前尺度≈{self.cfg.mm_per_px:.6f} mm/px（基于预览点击估算）")
                self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill="yellow", width=2)

    def run_analysis_thread(self):
        if not self.cfg.video_path:
            messagebox.showwarning("提示", "请先导入视频")
            return
        self.sync_cfg_from_ui()
        threading.Thread(target=self._run_analysis, daemon=True).start()

    def _run_analysis(self):
        try:
            def cb(frame_idx, total, processed):
                self.progress.config(text=f"处理中：原始帧 {frame_idx}/{total}，已分析 {processed} 帧")
            result = analyze_video(self.cfg, progress_callback=cb)
            self.progress.config(text=f"完成：{result['rows']} 行数据；输出：{result['output_dir']}")
            messagebox.showinfo("分析完成", f"输出目录：\n{result['output_dir']}")
        except Exception as e:
            messagebox.showerror("分析失败", str(e))


def main():
    app = AnalyzerApp()
    app.mainloop()
