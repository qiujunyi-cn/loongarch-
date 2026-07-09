"""
Defect Detection Desktop App — Board Edition v2
三面板布局：原始画面 | 检测结果 | 检测数据
支持：摄像头实时采集、定时自动检测、手动抓取检测、单张图片检测

PC acts as display/control panel only.
All YOLOv5n INT8 inference runs on Loongson 2K0300 board via TCP.

Author: WorkBuddy, 2026-07-08
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageGrab
import cv2
import numpy as np
import time
import os
import threading

from board_client import BoardClient

# ---- Constants ----
CLASS_NAMES = {0: "flat", 1: "good"}
CLASS_LABELS_CN = {0: "平牙(缺陷)", 1: "好牙(正常)"}

BG_COLOR = "#f0f2f5"
PANEL_BG = "#ffffff"
SIDEBAR_BG = "#ffffff"
ACCENT = "#1a73e8"
ACCENT_HOVER = "#1557b0"
DANGER = "#d93025"
SUCCESS = "#188038"
WARNING = "#e37400"
TEXT_PRIMARY = "#202124"
TEXT_SECONDARY = "#5f6368"
BORDER = "#dadce0"
CANVAS_BG = "#e8eaed"
TOOLBAR_BG = "#ffffff"

DEFAULT_BOARD_HOST = "192.168.137.35"
DEFAULT_BOARD_PORT = 9527
DEFAULT_CAPTURE_INTERVAL = 4  # seconds


class DefectApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("缺陷检测app")
        self.root.geometry("1400x820")
        self.root.configure(bg=BG_COLOR)
        self.root.minsize(1100, 650)

        # ---- Board state ----
        self.board_client = BoardClient(
            host=DEFAULT_BOARD_HOST, port=DEFAULT_BOARD_PORT
        )
        self.board_connected = False

        # ---- Image state ----
        self.original_image = None     # loaded image (file mode) or last captured frame
        self.annotated_image = None    # detection result image from board
        self.last_boxes = []
        self.last_elapsed = 0.0
        self.roi = None
        self.conf_threshold = tk.DoubleVar(value=0.25)

        # ---- Camera state ----
        self.camera = None             # cv2.VideoCapture
        self.camera_running = False
        self.camera_frame = None       # latest frame (BGR numpy)
        self.camera_lock = threading.Lock()
        # Camera list: [{"name": "USB摄像头 0", "id": 0, "type": "usb"}, {"name": "手机摄像头", "id": "http://...", "type": "ip"}]
        self.camera_list = []
        self.active_camera_id = None   # currently selected camera id (int or str)
        self.capture_interval = tk.IntVar(value=DEFAULT_CAPTURE_INTERVAL)
        self.auto_detect = tk.BooleanVar(value=False)
        self.detecting = False         # is a detection in progress?
        self.auto_timer_id = None      # after() id for auto-capture

        # ---- Detection history ----
        self.cumulative_count = 0
        self.history_detections = []  # list of dicts for summary
        self.panel1_photo = None
        self.panel2_photo = None

        # ---- Status ----
        self.status_text = tk.StringVar(value="就绪 — 请先连接板端服务器")

        self._build_ui()
        self._bind_shortcuts()

        # Auto-test board connection
        self.root.after(500, self._auto_test_connection)

        # Scan for cameras after UI is built
        self.root.after(800, self._scan_cameras)

        # Start camera display refresh loop
        self._camera_display_loop()

        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ==================================================================
    # UI Build — Top-Level Layout
    # ==================================================================

    def _build_ui(self):
        # -- Top toolbar --
        self._build_toolbar()

        # -- Main content area (3 panels + sidebar) --
        content = tk.Frame(self.root, bg=BG_COLOR)
        content.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        # Three panels in a horizontal paned window (resizable)
        self.panel_pw = tk.PanedWindow(
            content, orient=tk.HORIZONTAL,
            bg=BORDER, sashwidth=3, sashrelief=tk.FLAT,
        )
        self.panel_pw.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_panel1()  # 原始画面
        self._build_panel2()  # 检测结果
        self._build_panel3()  # 检测数据

        # Right sidebar
        self._build_sidebar(content)

        # -- Bottom status bar --
        self._build_statusbar()

    # ==================================================================
    # Top Toolbar
    # ==================================================================

    def _build_toolbar(self):
        toolbar = tk.Frame(
            self.root, bg=TOOLBAR_BG, height=42,
            highlightbackground=BORDER, highlightthickness=1,
        )
        toolbar.pack(fill=tk.X, side=tk.TOP)
        toolbar.pack_propagate(False)

        pad_l = {"padx": (8, 2), "pady": 5}
        pad_r = {"padx": (2, 8), "pady": 5}

        # Camera section
        tk.Label(
            toolbar, text="📷", font=("Arial", 14),
            bg=TOOLBAR_BG,
        ).pack(side=tk.LEFT, **pad_l)

        self.btn_camera = self._make_toolbar_btn(
            toolbar, "开启摄像头", ACCENT, "#ffffff", self._toggle_camera,
        )
        self.btn_camera.pack(side=tk.LEFT, padx=2, pady=5)

        # Camera selector (dynamic, shows available devices)
        tk.Label(
            toolbar, text="设备:", font=("Arial", 9),
            bg=TOOLBAR_BG, fg=TEXT_SECONDARY,
        ).pack(side=tk.LEFT, padx=(12, 2))

        self.cam_selector = ttk.Combobox(
            toolbar, values=["扫描中..."], width=20,
            font=("Arial", 9), state="readonly",
        )
        self.cam_selector.set("扫描中...")
        self.cam_selector.pack(side=tk.LEFT, padx=2)
        self.cam_selector.bind("<<ComboboxSelected>>", self._on_camera_change)

        # Refresh camera list button
        self._make_toolbar_btn(
            toolbar, "🔄", "#5f6368", "#ffffff", self._scan_cameras,
        ).pack(side=tk.LEFT, padx=2, pady=5)

        # Add IP camera button
        self._make_toolbar_btn(
            toolbar, "+IP", "#5f6368", "#ffffff", self._add_ip_camera,
        ).pack(side=tk.LEFT, padx=2, pady=5)

        # Separator
        tk.Frame(toolbar, width=1, bg=BORDER).pack(
            side=tk.LEFT, fill=tk.Y, padx=8, pady=6,
        )

        # Image buttons
        self._make_toolbar_btn(
            toolbar, "打开图片", "#5f6368", "#ffffff", self._open_image,
        ).pack(side=tk.LEFT, padx=2, pady=5)

        self._make_toolbar_btn(
            toolbar, "截图", "#5f6368", "#ffffff", self._screenshot_detect,
        ).pack(side=tk.LEFT, padx=2, pady=5)

        # Separator
        tk.Frame(toolbar, width=1, bg=BORDER).pack(
            side=tk.LEFT, fill=tk.Y, padx=8, pady=6,
        )

        # Auto detection controls
        self.cb_auto = tk.Checkbutton(
            toolbar, text="自动检测", variable=self.auto_detect,
            font=("Arial", 10), bg=TOOLBAR_BG, fg=TEXT_PRIMARY,
            activebackground=TOOLBAR_BG,
            command=self._on_auto_toggle,
            selectcolor=TOOLBAR_BG,
        )
        self.cb_auto.pack(side=tk.LEFT, padx=2, pady=5)

        tk.Label(
            toolbar, text="间隔:", font=("Arial", 9),
            bg=TOOLBAR_BG, fg=TEXT_SECONDARY,
        ).pack(side=tk.LEFT, padx=(6, 2))

        self.interval_spin = tk.Spinbox(
            toolbar, from_=1, to=60, increment=1,
            textvariable=self.capture_interval, width=3,
            font=("Arial", 9),
            command=self._on_interval_change,
        )
        self.interval_spin.pack(side=tk.LEFT, padx=2, pady=5)

        tk.Label(
            toolbar, text="秒", font=("Arial", 9),
            bg=TOOLBAR_BG, fg=TEXT_SECONDARY,
        ).pack(side=tk.LEFT, padx=(0, 8))

        # Capture & detect button
        self.btn_capture = self._make_toolbar_btn(
            toolbar, "🔍 抓取检测", SUCCESS, "#ffffff", self._capture_and_detect,
        )
        self.btn_capture.pack(side=tk.LEFT, padx=2, pady=5)

        # Separator
        tk.Frame(toolbar, width=1, bg=BORDER).pack(
            side=tk.LEFT, fill=tk.Y, padx=8, pady=6,
        )

        # ROI button
        self.roi_mode = tk.BooleanVar(value=False)
        self.btn_roi = self._make_toolbar_btn(
            toolbar, "框选ROI", "#5f6368", "#ffffff", self._toggle_roi_mode,
        )
        self.btn_roi.pack(side=tk.LEFT, padx=2, pady=5)

        self._make_toolbar_btn(
            toolbar, "清除ROI", "#5f6368", "#ffffff", self._clear_roi,
        ).pack(side=tk.LEFT, padx=2, pady=5)

        self.roi_info = tk.Label(
            toolbar, text="", font=("Arial", 9),
            bg=TOOLBAR_BG, fg=TEXT_SECONDARY,
        )
        self.roi_info.pack(side=tk.LEFT, padx=8)

        # Right side: status indicator
        self.conn_indicator = tk.Label(
            toolbar, text="◌ 连接中...", font=("Arial", 10, "bold"),
            bg=TOOLBAR_BG, fg=WARNING,
        )
        self.conn_indicator.pack(side=tk.RIGHT, padx=12)

        self.detect_indicator = tk.Label(
            toolbar, text="", font=("Arial", 10),
            bg=TOOLBAR_BG, fg=TEXT_SECONDARY,
        )
        self.detect_indicator.pack(side=tk.RIGHT, padx=4)

    def _make_toolbar_btn(self, parent, text, bg, fg, command):
        btn = tk.Button(
            parent, text=text, font=("Arial", 10),
            bg=bg, fg=fg, activebackground=bg, activeforeground=fg,
            relief=tk.FLAT, cursor="hand2",
            borderwidth=0, highlightthickness=0,
            padx=10, pady=2,
            command=command,
        )
        return btn

    # ==================================================================
    # Panel 1 — 原始画面
    # ==================================================================

    def _build_panel1(self):
        frame = tk.LabelFrame(
            self.panel_pw, text=" 原始画面 ",
            font=("Arial", 11, "bold"),
            bg=PANEL_BG, fg=TEXT_PRIMARY,
            relief=tk.GROOVE, borderwidth=1,
        )
        self.panel_pw.add(frame, minsize=300, stretch="always")

        # Canvas with scrollbars for image display
        canvas_frame = tk.Frame(frame, bg=PANEL_BG)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.p1_scroll_y = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL)
        self.p1_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.p1_scroll_x = tk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL)
        self.p1_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)

        self.p1_canvas = tk.Canvas(
            canvas_frame, bg=CANVAS_BG,
            yscrollcommand=self.p1_scroll_y.set,
            xscrollcommand=self.p1_scroll_x.set,
            highlightthickness=0, cursor="crosshair",
        )
        self.p1_canvas.pack(fill=tk.BOTH, expand=True)
        self.p1_scroll_y.config(command=self.p1_canvas.yview)
        self.p1_scroll_x.config(command=self.p1_canvas.xview)

        self.p1_label = tk.Label(
            self.p1_canvas, bg=CANVAS_BG,
            text="📷 摄像头未开启\n点击「开启摄像头」\n或「打开图片」",
            font=("Arial", 12), fg=TEXT_SECONDARY,
            justify="center",
        )
        self.p1_canvas.create_window(
            150, 200, window=self.p1_label, anchor="center",
        )

        # ROI drawing
        self.p1_roi_rect = None
        self.p1_drag_start = None
        self.p1_canvas.bind("<ButtonPress-1>", self._on_p1_mouse_down)
        self.p1_canvas.bind("<B1-Motion>", self._on_p1_mouse_drag)
        self.p1_canvas.bind("<ButtonRelease-1>", self._on_p1_mouse_up)

    # ==================================================================
    # Panel 2 — 检测结果
    # ==================================================================

    def _build_panel2(self):
        frame = tk.LabelFrame(
            self.panel_pw, text=" 检测结果 ",
            font=("Arial", 11, "bold"),
            bg=PANEL_BG, fg=TEXT_PRIMARY,
            relief=tk.GROOVE, borderwidth=1,
        )
        self.panel_pw.add(frame, minsize=300, stretch="always")

        canvas_frame = tk.Frame(frame, bg=PANEL_BG)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.p2_canvas = tk.Canvas(
            canvas_frame, bg="#fafafa",
            highlightthickness=0,
        )
        self.p2_canvas.pack(fill=tk.BOTH, expand=True)

        self.p2_label = tk.Label(
            self.p2_canvas, bg="#fafafa",
            text="等待检测...\n检测完成后\n结果显示在此处",
            font=("Arial", 12), fg=TEXT_SECONDARY,
            justify="center",
        )
        self.p2_canvas.create_window(
            150, 200, window=self.p2_label, anchor="center",
        )

    # ==================================================================
    # Panel 3 — 检测数据
    # ==================================================================

    def _build_panel3(self):
        frame = tk.LabelFrame(
            self.panel_pw, text=" 检测数据 ",
            font=("Arial", 11, "bold"),
            bg=PANEL_BG, fg=TEXT_PRIMARY,
            relief=tk.GROOVE, borderwidth=1,
        )
        self.panel_pw.add(frame, minsize=250, stretch="never")

        # Treeview for detection results
        columns = ("#", "类别", "置信度", "坐标")
        self.p3_tree = ttk.Treeview(
            frame, columns=columns, show="headings",
            height=10,
        )
        self.p3_tree.heading("#", text="#", anchor="center")
        self.p3_tree.heading("类别", text="类别", anchor="center")
        self.p3_tree.heading("置信度", text="置信度", anchor="center")
        self.p3_tree.heading("坐标", text="坐标 (x1,y1,x2,y2)", anchor="w")

        self.p3_tree.column("#", width=30, anchor="center")
        self.p3_tree.column("类别", width=80, anchor="center")
        self.p3_tree.column("置信度", width=70, anchor="center")
        self.p3_tree.column("坐标", width=150, anchor="w")

        # Scrollbar
        p3_scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.p3_tree.yview)
        self.p3_tree.configure(yscrollcommand=p3_scroll.set)

        self.p3_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        p3_scroll.pack(side=tk.RIGHT, fill=tk.Y, pady=4)

        # Summary frame below tree
        self.p3_summary = tk.Frame(frame, bg=PANEL_BG, height=80)
        self.p3_summary.pack(fill=tk.X, side=tk.BOTTOM, padx=8, pady=(0, 8))
        self.p3_summary.pack_propagate(False)

        self.p3_summary_text = tk.Label(
            self.p3_summary, text="等待检测...",
            font=("Arial", 10), bg=PANEL_BG, fg=TEXT_SECONDARY,
            justify="left",
        )
        self.p3_summary_text.pack(anchor="w", pady=4)

        # Tag colors for tree items
        self.p3_tree.tag_configure("flat", foreground=DANGER)
        self.p3_tree.tag_configure("good", foreground=SUCCESS)

    # ==================================================================
    # Sidebar
    # ==================================================================

    def _build_sidebar(self, parent):
        sidebar = tk.Frame(
            parent, bg=SIDEBAR_BG, width=220,
            highlightbackground=BORDER, highlightthickness=1,
        )
        sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        sidebar.pack_propagate(False)

        pad = {"padx": 12, "pady": 3, "fill": tk.X}

        # Title
        tk.Label(
            sidebar, text="控制面板", font=("Arial", 13, "bold"),
            bg=SIDEBAR_BG, fg=TEXT_PRIMARY,
        ).pack(padx=12, pady=(12, 8), anchor="w")

        # ---- Board connection ----
        conn_frame = tk.Frame(
            sidebar, bg="#f0f7ff",
            highlightbackground="#c6dafc", highlightthickness=1,
        )
        conn_frame.pack(fill=tk.X, padx=12, pady=(0, 6))

        tk.Label(
            conn_frame, text="板端服务器", font=("Arial", 9, "bold"),
            bg="#f0f7ff", fg=TEXT_PRIMARY,
        ).pack(padx=8, pady=(6, 2), anchor="w")

        host_row = tk.Frame(conn_frame, bg="#f0f7ff")
        host_row.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(
            host_row, text="IP:", font=("Arial", 9),
            bg="#f0f7ff", fg=TEXT_SECONDARY, width=3, anchor="w",
        ).pack(side=tk.LEFT)
        self.host_var = tk.StringVar(value=DEFAULT_BOARD_HOST)
        tk.Entry(
            host_row, textvariable=self.host_var, font=("Arial", 9),
            width=14, relief=tk.SOLID, borderwidth=1,
        ).pack(side=tk.LEFT)

        port_row = tk.Frame(conn_frame, bg="#f0f7ff")
        port_row.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(
            port_row, text="端口:", font=("Arial", 9),
            bg="#f0f7ff", fg=TEXT_SECONDARY, width=3, anchor="w",
        ).pack(side=tk.LEFT)
        self.port_var = tk.StringVar(value=str(DEFAULT_BOARD_PORT))
        tk.Entry(
            port_row, textvariable=self.port_var, font=("Arial", 9),
            width=6, relief=tk.SOLID, borderwidth=1,
        ).pack(side=tk.LEFT)

        self._make_sidebar_btn(
            conn_frame, "重新连接", ACCENT, "#ffffff",
            self._apply_connection, height=26, font_size=9,
        ).pack(padx=8, pady=(4, 6), fill=tk.X)

        # Separator
        tk.Frame(sidebar, height=1, bg=BORDER).pack(fill=tk.X, padx=12, pady=4)

        # ---- Confidence ----
        tk.Label(
            sidebar, text="置信度阈值", font=("Arial", 10),
            bg=SIDEBAR_BG, fg=TEXT_PRIMARY,
        ).pack(padx=12, pady=(4, 0), anchor="w")

        slider_frame = tk.Frame(sidebar, bg=SIDEBAR_BG)
        slider_frame.pack(fill=tk.X, padx=12, pady=(0, 2))
        tk.Scale(
            slider_frame, from_=0.1, to=0.9, resolution=0.05,
            orient=tk.HORIZONTAL, variable=self.conf_threshold,
            bg=SIDEBAR_BG, highlightthickness=0, length=180,
            command=lambda v: self.conf_label.config(text=f"{float(v):.2f}"),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.conf_label = tk.Label(
            slider_frame, text="0.25", font=("Arial", 10, "bold"),
            width=4, bg=SIDEBAR_BG, fg=TEXT_PRIMARY,
        )
        self.conf_label.pack(side=tk.RIGHT)

        # ---- Save button ----
        self._make_sidebar_btn(
            sidebar, "保存结果", "#5f6368", "#ffffff", self._save_result,
        ).pack(**pad)

        # Separator
        tk.Frame(sidebar, height=1, bg=BORDER).pack(fill=tk.X, padx=12, pady=6)

        # ---- Instructions ----
        tk.Label(
            sidebar, text="操作说明", font=("Arial", 10, "bold"),
            bg=SIDEBAR_BG, fg=TEXT_PRIMARY,
        ).pack(padx=12, pady=(0, 4), anchor="w")

        instructions = (
            "1. 确认板端已连接(绿灯)\n"
            "2. 开启摄像头或打开图片\n"
            "   USB自动识别 / 点+IP\n"
            "   添加手机摄像头\n"
            "3. 可选: 框选ROI\n"
            "4. 点击「抓取检测」\n"
            "   或开启自动检测\n"
            "5. 查看检测结果面板\n"
            "6. 板端推理约60-100秒"
        )
        tk.Label(
            sidebar, text=instructions, font=("Arial", 8),
            bg=SIDEBAR_BG, fg=TEXT_SECONDARY, justify="left",
        ).pack(padx=12, anchor="w")

    def _make_sidebar_btn(self, parent, text, bg, fg, command, height=30, font_size=10):
        btn = tk.Button(
            parent, text=text, font=("Arial", font_size),
            bg=bg, fg=fg, activebackground=bg, activeforeground=fg,
            relief=tk.FLAT, cursor="hand2",
            borderwidth=0, highlightthickness=0,
            height=height // 20 if height > 20 else 1,
            command=command,
        )
        return btn

    # ==================================================================
    # Status Bar
    # ==================================================================

    def _build_statusbar(self):
        status = tk.Frame(self.root, bg="#202124", height=26)
        status.pack(fill=tk.X, side=tk.BOTTOM)
        status.pack_propagate(False)

        tk.Label(
            status, textvariable=self.status_text, font=("Arial", 9),
            bg="#202124", fg="#e8eaed", anchor="w",
        ).pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        self.status_dim = tk.Label(
            status, text="", font=("Arial", 9),
            bg="#202124", fg="#9aa0a6",
        )
        self.status_dim.pack(side=tk.RIGHT, padx=10)

    # ==================================================================
    # Keyboard Shortcuts
    # ==================================================================

    def _bind_shortcuts(self):
        self.root.bind("<Control-o>", lambda e: self._open_image())
        self.root.bind("<Control-d>", lambda e: self._capture_and_detect())
        self.root.bind("<Control-s>", lambda e: self._save_result())
        self.root.bind("<Escape>", lambda e: self._clear_roi())

    # ==================================================================
    # Board Connection
    # ==================================================================

    def _auto_test_connection(self):
        self._test_connection()

    def _test_connection(self):
        self.status_text.set("正在连接板端服务器...")
        self._update_conn_indicator("connecting")

        def _test():
            ok = self.board_client.test_connection()
            self.root.after(0, lambda: self._on_connection_result(ok))

        threading.Thread(target=_test, daemon=True).start()

    def _on_connection_result(self, ok):
        self.board_connected = ok
        if ok:
            self.status_text.set(
                f"已连接 — {self.board_client.host}:{self.board_client.port}"
            )
            self._update_conn_indicator("connected")
        else:
            self.status_text.set(
                f"未连接 — 请启动板端服务器 ({self.board_client.host}:{self.board_client.port})"
            )
            self._update_conn_indicator("disconnected")

    def _apply_connection(self):
        host = self.host_var.get().strip()
        try:
            port = int(self.port_var.get().strip())
        except ValueError:
            messagebox.showwarning("错误", "端口号必须是数字")
            return
        self.board_client.host = host
        self.board_client.port = port
        self._test_connection()

    def _update_conn_indicator(self, state):
        colors = {
            "connected": SUCCESS,
            "disconnected": DANGER,
            "connecting": WARNING,
        }
        texts = {
            "connected": "● 已连接",
            "disconnected": "● 未连接",
            "connecting": "◌ 连接中...",
        }
        self.conn_indicator.config(
            text=texts.get(state, "未知"),
            fg=colors.get(state, TEXT_SECONDARY),
        )

    # ==================================================================
    # Camera Scanning & Management
    # ==================================================================

    def _scan_cameras(self):
        """Scan for available cameras (USB indices + remember IP cameras)."""
        self.cam_selector.set("扫描中...")
        self.status_text.set("正在扫描摄像头...")
        self.root.update()

        # Keep existing IP cameras
        ip_cameras = [c for c in self.camera_list if c.get("type") == "ip"]

        new_list = []
        # Scan USB camera indices 0-10
        for idx in range(11):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                # Try to get camera name
                name = f"USB摄像头 {idx}"
                try:
                    backend_name = cap.getBackendName()
                    if backend_name:
                        name = f"USB[{idx}] {backend_name}"
                except Exception:
                    pass
                new_list.append({"name": name, "id": idx, "type": "usb"})
                cap.release()

        # Merge IP cameras back
        self.camera_list = new_list + ip_cameras

        # Update dropdown
        names = [c["name"] for c in self.camera_list]
        self.cam_selector["values"] = names

        if self.camera_list:
            # Keep current selection if still valid
            if self.active_camera_id is not None:
                found = False
                for i, c in enumerate(self.camera_list):
                    if c["id"] == self.active_camera_id:
                        self.cam_selector.current(i)
                        found = True
                        break
                if not found:
                    self.cam_selector.current(0)
                    self.active_camera_id = self.camera_list[0]["id"]
            else:
                self.cam_selector.current(0)
                self.active_camera_id = self.camera_list[0]["id"]
            self.status_text.set(
                f"发现 {len(new_list)} 个USB摄像头 + {len(ip_cameras)} 个IP摄像头"
            )
        else:
            self.cam_selector.set("未发现摄像头")
            self.active_camera_id = None
            self.status_text.set("未发现摄像头 — 可点击 +IP 添加手机摄像头")

    def _add_ip_camera(self):
        """Open dialog to add an IP camera (e.g. DroidCam)."""
        dialog = tk.Toplevel(self.root)
        dialog.title("添加IP摄像头")
        dialog.geometry("420x220")
        dialog.configure(bg=PANEL_BG)
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        # Center on parent
        dialog.update_idletasks()
        px = self.root.winfo_x() + (self.root.winfo_width() - 420) // 2
        py = self.root.winfo_y() + (self.root.winfo_height() - 220) // 2
        dialog.geometry(f"+{px}+{py}")

        tk.Label(
            dialog, text="添加IP摄像头", font=("Arial", 13, "bold"),
            bg=PANEL_BG, fg=TEXT_PRIMARY,
        ).pack(padx=16, pady=(14, 2), anchor="w")

        tk.Label(
            dialog,
            text="手机安装 DroidCam / IP摄像头 APP 后，\n"
                 "输入APP显示的IP地址和端口:",
            font=("Arial", 9), bg=PANEL_BG, fg=TEXT_SECONDARY,
            justify="left",
        ).pack(padx=16, anchor="w")

        # URL input
        url_frame = tk.Frame(dialog, bg=PANEL_BG)
        url_frame.pack(fill=tk.X, padx=16, pady=(8, 2))
        tk.Label(
            url_frame, text="URL:", font=("Arial", 10),
            bg=PANEL_BG, fg=TEXT_PRIMARY,
        ).pack(side=tk.LEFT)
        url_var = tk.StringVar(value="http://192.168.1.100:4747/video")
        url_entry = tk.Entry(
            url_frame, textvariable=url_var, font=("Arial", 10),
            width=35, relief=tk.SOLID, borderwidth=1,
        )
        url_entry.pack(side=tk.LEFT, padx=(4, 0), fill=tk.X, expand=True)
        url_entry.select_range(0, tk.END)
        url_entry.focus_set()

        # Name input
        name_frame = tk.Frame(dialog, bg=PANEL_BG)
        name_frame.pack(fill=tk.X, padx=16, pady=(4, 2))
        tk.Label(
            name_frame, text="名称:", font=("Arial", 10),
            bg=PANEL_BG, fg=TEXT_PRIMARY,
        ).pack(side=tk.LEFT)
        name_var = tk.StringVar(value="手机摄像头")
        tk.Entry(
            name_frame, textvariable=name_var, font=("Arial", 10),
            width=20, relief=tk.SOLID, borderwidth=1,
        ).pack(side=tk.LEFT, padx=(4, 0))

        # Hint
        tk.Label(
            dialog,
            text="DroidCam 默认: http://手机IP:4747/video\n"
                 "IP摄像头APP: http://手机IP:8080/video",
            font=("Arial", 8), bg=PANEL_BG, fg=TEXT_SECONDARY,
            justify="left",
        ).pack(padx=16, pady=(4, 0), anchor="w")

        def _do_add():
            url = url_var.get().strip()
            name = name_var.get().strip()
            if not url:
                messagebox.showwarning("错误", "请输入IP摄像头URL", parent=dialog)
                return
            if not name:
                name = f"IP摄像头 {url}"

            # Add to list
            entry = {"name": name, "id": url, "type": "ip"}
            self.camera_list.append(entry)

            # Update dropdown
            names = [c["name"] for c in self.camera_list]
            self.cam_selector["values"] = names
            self.cam_selector.set(name)
            self.active_camera_id = url

            self.status_text.set(f"已添加IP摄像头: {name}")
            dialog.destroy()

        btn_frame = tk.Frame(dialog, bg=PANEL_BG)
        btn_frame.pack(fill=tk.X, padx=16, pady=(10, 12))
        tk.Button(
            btn_frame, text="取消", font=("Arial", 10),
            bg="#5f6368", fg="#ffffff", relief=tk.FLAT,
            padx=16, pady=4, cursor="hand2",
            command=dialog.destroy,
        ).pack(side=tk.RIGHT, padx=(6, 0))
        tk.Button(
            btn_frame, text="添加", font=("Arial", 10),
            bg=ACCENT, fg="#ffffff", relief=tk.FLAT,
            padx=20, pady=4, cursor="hand2",
            command=_do_add,
        ).pack(side=tk.RIGHT)

    # ==================================================================
    # Camera Start / Stop
    # ==================================================================

    def _toggle_camera(self):
        if self.camera_running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        """Start camera capture (USB or IP)."""
        if self.active_camera_id is None:
            messagebox.showerror("摄像头错误", "请先选择或添加摄像头设备")
            return

        cam_id = self.active_camera_id

        # Try to open camera
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            # If USB camera failed, try scanning again
            if isinstance(cam_id, int):
                cap.release()
                messagebox.showerror(
                    "摄像头错误",
                    f"无法打开摄像头 (设备 {cam_id})\n请尝试点击🔄刷新设备列表",
                )
                return
            else:
                cap.release()
                messagebox.showerror(
                    "摄像头错误",
                    f"无法连接到IP摄像头:\n{cam_id}\n\n请检查:\n"
                    "1. 手机和电脑在同一WiFi\n"
                    "2. IP地址和端口正确\n"
                    "3. 手机APP(DroidCam/IP摄像头)已启动",
                )
                return

        # Test read one frame
        ret, test_frame = cap.read()
        if not ret or test_frame is None:
            cap.release()
            messagebox.showerror(
                "摄像头错误",
                f"摄像头已连接但无法读取画面\n请检查摄像头是否被其他程序占用",
            )
            return

        self.camera = cap
        self.camera_running = True

        # Find camera name for display
        cam_name = str(cam_id)
        for c in self.camera_list:
            if c["id"] == cam_id:
                cam_name = c["name"]
                break

        self.btn_camera.config(
            text="关闭摄像头", bg=DANGER, fg="#ffffff",
            activebackground=DANGER, activeforeground="#ffffff",
        )

        # Clear loaded image
        self.original_image = None
        self.annotated_image = None
        self.last_boxes = []
        self.roi = None
        self._update_panel3_clear()

        self.status_text.set(f"摄像头已开启: {cam_name}")
        self._update_panel1_placeholder("📷 摄像头启动中...")

        # Start capture thread
        threading.Thread(target=self._camera_thread, daemon=True).start()

        # Start auto-detect if enabled
        if self.auto_detect.get():
            self._schedule_auto_capture()

    def _stop_camera(self):
        """Stop camera capture."""
        self.camera_running = False

        if self.camera:
            self.camera.release()
            self.camera = None

        self.btn_camera.config(
            text="开启摄像头", bg=ACCENT, fg="#ffffff",
            activebackground=ACCENT, activeforeground="#ffffff",
        )

        # Cancel auto timer
        if self.auto_timer_id:
            self.root.after_cancel(self.auto_timer_id)
            self.auto_timer_id = None

        self.detect_indicator.config(text="")
        self.status_text.set("摄像头已关闭")
        self._update_panel1_placeholder("📷 摄像头未开启\n点击「开启摄像头」\n或「打开图片」")

    def _on_camera_change(self, event=None):
        """Handle camera device selection change."""
        sel = self.cam_selector.current()
        if sel < 0 or sel >= len(self.camera_list):
            return
        new_id = self.camera_list[sel]["id"]
        if new_id != self.active_camera_id:
            self.active_camera_id = new_id
            if self.camera_running:
                self._stop_camera()
                self._start_camera()

    def _camera_thread(self):
        """Background thread: continuously grab frames from camera."""
        frame_interval = 0.1  # ~10fps for live display
        last_time = 0

        while self.camera_running and self.camera and self.camera.isOpened():
            now = time.time()
            if now - last_time < frame_interval:
                time.sleep(0.01)
                continue
            last_time = now

            ret, frame = self.camera.read()
            if not ret:
                time.sleep(0.1)
                continue

            with self.camera_lock:
                self.camera_frame = frame.copy()

    def _camera_display_loop(self):
        """UI timer: refresh Panel 1 with latest camera frame (~15fps)."""
        if self.camera_running:
            with self.camera_lock:
                frame = self.camera_frame.copy() if self.camera_frame is not None else None

            if frame is not None:
                self._update_panel1_image(frame)

        self.root.after(66, self._camera_display_loop)  # ~15fps

    # ==================================================================
    # Auto Detection
    # ==================================================================

    def _on_auto_toggle(self):
        """Handle auto-detect checkbox toggle."""
        if self.auto_detect.get():
            if not self.camera_running:
                messagebox.showinfo("提示", "请先开启摄像头再启用自动检测")
                self.auto_detect.set(False)
                return
            self.status_text.set(
                f"自动检测已开启 (间隔 {self.capture_interval.get()}s)"
            )
            self._schedule_auto_capture()
        else:
            if self.auto_timer_id:
                self.root.after_cancel(self.auto_timer_id)
                self.auto_timer_id = None
            self.status_text.set("自动检测已关闭")
            self.detect_indicator.config(text="")

    def _on_interval_change(self):
        """Handle capture interval change."""
        if self.auto_detect.get():
            self.status_text.set(
                f"自动检测间隔已更新 ({self.capture_interval.get()}s)"
            )

    def _schedule_auto_capture(self):
        """Schedule next auto-capture."""
        if not self.auto_detect.get() or not self.camera_running:
            return

        interval_ms = self.capture_interval.get() * 1000

        def _do_auto():
            if not self.auto_detect.get() or not self.camera_running:
                return
            if not self.detecting:
                self._capture_and_detect()
            # Schedule next regardless
            self.auto_timer_id = self.root.after(interval_ms, _do_auto)

        self.auto_timer_id = self.root.after(interval_ms, _do_auto)

    # ==================================================================
    # Capture & Detect
    # ==================================================================

    def _capture_and_detect(self):
        """Capture current frame (from camera) and send to board for detection."""
        if self.detecting:
            self.status_text.set("检测进行中，请等待当前检测完成...")
            return

        if not self.board_connected:
            messagebox.showwarning(
                "未连接",
                f"未连接到板端服务器 ({self.board_client.host}:{self.board_client.port})",
            )
            return

        # Get frame to send
        if self.camera_running:
            with self.camera_lock:
                if self.camera_frame is None:
                    messagebox.showwarning("提示", "摄像头尚未就绪")
                    return
                frame = self.camera_frame.copy()
            source = "camera"
            mode_str = f"摄像头采集 ({frame.shape[1]}x{frame.shape[0]})"
        elif self.original_image is not None:
            frame = self.original_image.copy()
            source = "image"
            mode_str = f"图片 ({frame.shape[1]}x{frame.shape[0]})"
        else:
            messagebox.showwarning("提示", "请先开启摄像头或打开图片")
            return

        # Display captured frame in Panel 1
        self._update_panel1_image(frame)

        # Apply ROI if set
        if self.roi:
            x1, y1, x2, y2 = [int(v) for v in self.roi]
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(x1, min(x2, w))
            y2 = max(y1, min(y2, h))
            if x2 > x1 and y2 > y1:
                send_img = frame[y1:y2, x1:x2].copy()
                roi_offset = (x1, y1)
                mode_str += f" → ROI ({x2-x1}x{y2-y1})"
            else:
                send_img = frame
                roi_offset = (0, 0)
        else:
            send_img = frame
            roi_offset = (0, 0)

        conf = self.conf_threshold.get()

        # Update UI state
        self.detecting = True
        self.status_text.set(f"发送 {send_img.shape[1]}x{send_img.shape[0]} 到板端...")
        self.detect_indicator.config(text="⏳ 检测中...", fg=WARNING)
        self.btn_capture.config(state=tk.DISABLED, text="⏳ 检测中...")
        self.root.update()

        # Run in background thread
        def _detect_thread():
            el = 0.0
            result_img = None
            try:
                detections, result_img, el = self.board_client.detect(
                    send_img, conf_threshold=conf
                )
            except Exception as e:
                detections = None
                error_msg = str(e)
            else:
                error_msg = None

            self.root.after(0, lambda: self._on_detect_done(
                detections, error_msg, roi_offset, mode_str, el, result_img, frame,
            ))

        threading.Thread(target=_detect_thread, daemon=True).start()

    def _on_detect_done(self, detections, error_msg, roi_offset, mode_str,
                        elapsed, board_result_img, original_frame):
        """Handle detection results (called on UI thread)."""
        self.detecting = False
        self.btn_capture.config(state=tk.NORMAL, text="🔍 抓取检测")

        if error_msg:
            self.status_text.set(f"检测失败: {error_msg}")
            self.detect_indicator.config(text="❌ 失败", fg=DANGER)
            messagebox.showerror("板端错误", f"检测失败:\n{error_msg}")
            return

        if detections is None:
            self.status_text.set("检测失败: 未知错误")
            self.detect_indicator.config(text="❌ 失败", fg=DANGER)
            return

        # Map ROI-relative coordinates back to full image
        ox, oy = roi_offset
        for box in detections:
            box["x1"] += ox
            box["y1"] += oy
            box["x2"] += ox
            box["y2"] += oy

        self.last_boxes = detections
        self.last_elapsed = elapsed

        # Store the original capture frame for reference
        self.original_image = original_frame

        # --- Panel 2: Annotated result image ---
        # Always draw locally with visible, consistent colors (ignore board's
        # faint/blue-tinted annotation). Use original detections before ROI
        # offset so that boxes line up on the frame that was sent to board.
        local_dets = [dict(d) for d in detections]  # copy before offset mapping
        # reverse the offset for drawing on the sent frame
        if board_result_img is None or True:  # always use local drawing for visibility
            for d in local_dets:
                d["x1"] -= ox
                d["y1"] -= oy
                d["x2"] -= ox
                d["y2"] -= oy
            self.annotated_image = self._draw_boxes(original_frame, local_dets)
        else:
            self.annotated_image = board_result_img

        # Draw ROI rect on annotated image (in full-image coords)
        if self.roi:
            x1, y1, x2, y2 = [int(v) for v in self.roi]
            cv2.rectangle(
                self.annotated_image, (x1, y1), (x2, y2), (255, 165, 0), 2,
            )

        self._update_panel2_image(self.annotated_image)

        # --- Panel 3: Detection data ---
        self._update_panel3_results(detections, elapsed)

        # --- Status ---
        if detections:
            top = detections[0]
            self.status_text.set(
                f"检测完成 [{mode_str}]: {top['label_cn']} "
                f"(置信度 {top['conf']:.2%}) | 板端耗时 {elapsed:.1f}s"
            )
            self.detect_indicator.config(
                text=f"✅ {len(detections)}个目标 {elapsed:.1f}s", fg=SUCCESS,
            )
        else:
            self.status_text.set(
                f"检测完成 [{mode_str}]: 未检测到目标 | 板端耗时 {elapsed:.1f}s"
            )
            self.detect_indicator.config(
                text=f"✅ 无目标 {elapsed:.1f}s", fg=SUCCESS,
            )

    # ==================================================================
    # Open Image / Screenshot
    # ==================================================================

    def _open_image(self):
        """Open an image file for detection."""
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("错误", f"无法读取图片:\n{path}")
            return

        # Stop camera if running
        if self.camera_running:
            self._stop_camera()

        self.original_image = img
        self.annotated_image = None
        self.last_boxes = []
        self.roi = None
        self._clear_roi()

        self._update_panel1_image(img)
        self._update_panel2_clear()
        self._update_panel3_clear()

        h, w = img.shape[:2]
        self.status_text.set(f"已加载: {os.path.basename(path)} ({w}x{h})")
        self.status_dim.config(text=f"{w} x {h}")

    def _screenshot_detect(self):
        """Take a screenshot."""
        self.status_text.set("正在截图...")
        self.root.update()
        self.root.iconify()
        time.sleep(0.3)

        try:
            screenshot = ImageGrab.grab()
            img = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        except Exception as e:
            self.root.deiconify()
            messagebox.showerror("错误", f"截图失败:\n{e}")
            self.status_text.set("截图失败")
            return

        self.root.deiconify()

        # Stop camera if running
        if self.camera_running:
            self._stop_camera()

        self.original_image = img
        self.annotated_image = None
        self.last_boxes = []
        self.roi = None
        self._clear_roi()

        self._update_panel1_image(img)
        self._update_panel2_clear()
        self._update_panel3_clear()

        h, w = img.shape[:2]
        self.status_text.set(f"截图完成 ({w}x{h}) — 框选ROI后点击检测")
        self.status_dim.config(text=f"{w} x {h}")

    # ==================================================================
    # Save Result
    # ==================================================================

    def _save_result(self):
        if self.annotated_image is None:
            messagebox.showinfo("提示", "没有检测结果可保存")
            return
        path = filedialog.asksaveasfilename(
            title="保存结果",
            defaultextension=".png",
            filetypes=[
                ("PNG", "*.png"), ("JPEG", "*.jpg"), ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        cv2.imwrite(path, self.annotated_image)
        self.status_text.set(f"结果已保存: {os.path.basename(path)}")

    # ==================================================================
    # ROI
    # ==================================================================

    def _toggle_roi_mode(self):
        current = self.roi_mode.get()
        self.roi_mode.set(not current)
        if self.roi_mode.get():
            self.btn_roi.config(bg=DANGER, fg="#ffffff", text="ROI模式: 开")
        else:
            self.btn_roi.config(bg="#5f6368", fg="#ffffff", text="框选ROI")
            self._clear_p1_roi_rect()

    def _clear_roi(self):
        self.roi = None
        self.roi_info.config(text="")
        self._clear_p1_roi_rect()
        self.roi_mode.set(False)
        self.btn_roi.config(bg="#5f6368", fg="#ffffff", text="框选ROI")

    def _clear_p1_roi_rect(self):
        if self.p1_roi_rect:
            self.p1_canvas.delete(self.p1_roi_rect)
            self.p1_roi_rect = None

    # ==================================================================
    # Panel 1 Mouse Events (ROI drawing)
    # ==================================================================

    def _canvas_to_p1_image(self, cx, cy):
        """Convert Panel 1 canvas coordinates to image coordinates."""
        if self.original_image is None and self.camera_frame is None:
            return None, None

        # Get current display image size
        p1_img = self._get_p1_display_image()
        if p1_img is None:
            return None, None

        h, w = p1_img.shape[:2]
        p1_w = max(1, self.p1_canvas.winfo_width())
        p1_h = max(1, self.p1_canvas.winfo_height())

        scale = min(p1_w / w, p1_h / h, 1.0)
        disp_w = int(w * scale)
        disp_h = int(h * scale)

        offset_x = (p1_w - disp_w) // 2
        offset_y = (p1_h - disp_h) // 2

        img_x = (cx - offset_x) / scale
        img_y = (cy - offset_y) / scale
        return img_x, img_y

    def _get_p1_display_image(self):
        """Get the image currently displayed in Panel 1."""
        if self.camera_running:
            with self.camera_lock:
                return self.camera_frame.copy() if self.camera_frame is not None else None
        elif self.original_image is not None:
            return self.original_image
        return None

    def _on_p1_mouse_down(self, event):
        if not self.roi_mode.get():
            return
        img_x, img_y = self._canvas_to_p1_image(event.x, event.y)
        if img_x is None:
            return
        self.p1_drag_start = (img_x, img_y)
        self.roi = None
        self._clear_p1_roi_rect()

    def _on_p1_mouse_drag(self, event):
        if not self.roi_mode.get() or not self.p1_drag_start:
            return
        img_x, img_y = self._canvas_to_p1_image(event.x, event.y)
        if img_x is None:
            return
        sx, sy = self.p1_drag_start
        self.roi = (
            min(sx, img_x), min(sy, img_y),
            max(sx, img_x), max(sy, img_y),
        )
        self.roi_info.config(
            text=f"ROI: {int(abs(img_x - sx))}x{int(abs(img_y - sy))}"
        )
        self._draw_roi_on_p1()

    def _on_p1_mouse_up(self, event):
        if not self.roi_mode.get():
            return
        self.p1_drag_start = None
        if self.roi:
            x1, y1, x2, y2 = self.roi
            w, h = int(abs(x2 - x1)), int(abs(y2 - y1))
            self.roi_info.config(text=f"ROI: {w}x{h} | 点击「抓取检测」")
        self._draw_roi_on_p1()

    def _draw_roi_on_p1(self):
        """Draw ROI rectangle on Panel 1 canvas."""
        self._clear_p1_roi_rect()
        if not self.roi:
            return

        p1_img = self._get_p1_display_image()
        if p1_img is None:
            return
        h, w = p1_img.shape[:2]
        p1_w = max(1, self.p1_canvas.winfo_width())
        p1_h = max(1, self.p1_canvas.winfo_height())
        scale = min(p1_w / w, p1_h / h, 1.0)
        off_x = (p1_w - int(w * scale)) // 2
        off_y = (p1_h - int(h * scale)) // 2

        x1, y1, x2, y2 = self.roi
        canvas_x1 = x1 * scale + off_x
        canvas_y1 = y1 * scale + off_y
        canvas_x2 = x2 * scale + off_x
        canvas_y2 = y2 * scale + off_y

        self.p1_roi_rect = self.p1_canvas.create_rectangle(
            canvas_x1, canvas_y1, canvas_x2, canvas_y2,
            outline="#ff6d01", width=2, dash=(6, 3),
        )

    # ==================================================================
    # Panel Update Methods
    # ==================================================================

    def _update_panel1_placeholder(self, text):
        """Show placeholder text in Panel 1."""
        self.p1_canvas.delete("all")
        self.p1_label = tk.Label(
            self.p1_canvas, bg=CANVAS_BG,
            text=text, font=("Arial", 12), fg=TEXT_SECONDARY,
            justify="center",
        )
        self.p1_canvas.create_window(
            self.p1_canvas.winfo_width() // 2 or 150,
            self.p1_canvas.winfo_height() // 2 or 200,
            window=self.p1_label, anchor="center",
        )

    def _update_panel1_image(self, img_bgr):
        """Update Panel 1 with an image."""
        if img_bgr is None:
            return

        # Clear canvas
        self.p1_canvas.delete("all")
        self.p1_roi_rect = None

        # Resize to fit panel
        p1_w = max(100, self.p1_canvas.winfo_width())
        p1_h = max(100, self.p1_canvas.winfo_height())
        h, w = img_bgr.shape[:2]
        scale = min(p1_w / w, p1_h / h, 1.0) * 0.95
        new_w, new_h = int(w * scale), int(h * scale)

        display = cv2.resize(img_bgr, (new_w, new_h))
        img_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        self.panel1_photo = ImageTk.PhotoImage(pil_img)

        off_x = (p1_w - new_w) // 2
        off_y = (p1_h - new_h) // 2

        self.p1_canvas.create_image(
            off_x, off_y, anchor="nw", image=self.panel1_photo,
        )

        # Redraw ROI if exists
        if self.roi:
            self._draw_roi_on_p1()

        w_orig, h_orig = w, h
        self.status_dim.config(text=f"{w_orig} x {h_orig}")

    def _update_panel2_image(self, img_bgr):
        """Update Panel 2 with annotated result image."""
        if img_bgr is None:
            self._update_panel2_clear()
            return

        self.p2_canvas.delete("all")

        p2_w = max(100, self.p2_canvas.winfo_width())
        p2_h = max(100, self.p2_canvas.winfo_height())
        h, w = img_bgr.shape[:2]
        scale = min(p2_w / w, p2_h / h, 1.0) * 0.95
        new_w, new_h = int(w * scale), int(h * scale)

        display = cv2.resize(img_bgr, (new_w, new_h))
        img_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        self.panel2_photo = ImageTk.PhotoImage(pil_img)

        off_x = (p2_w - new_w) // 2
        off_y = (p2_h - new_h) // 2

        self.p2_canvas.create_image(
            off_x, off_y, anchor="nw", image=self.panel2_photo,
        )

    def _update_panel2_clear(self):
        """Clear Panel 2."""
        self.p2_canvas.delete("all")
        self.panel2_photo = None

    def _update_panel3_clear(self):
        """Clear Panel 3 history."""
        for item in self.p3_tree.get_children():
            self.p3_tree.delete(item)
        self.p3_summary_text.config(
            text="等待检测...", fg=TEXT_SECONDARY,
        )
        self.cumulative_count = 0
        self.history_detections.clear()

    def _update_panel3_results(self, detections, elapsed):
        """Update Panel 3: append detection results, keep max 20 rows."""
        if not detections:
            self.cumulative_count += 1
            idx = self.cumulative_count
            self.p3_tree.insert(
                "", "end",
                values=(idx, "—", "未检出", "—"),
                tags=("",),
            )
        else:
            # Sort by confidence descending for this batch
            sorted_dets = sorted(detections, key=lambda d: d.get("conf", 0), reverse=True)
            for det in sorted_dets:
                self.cumulative_count += 1
                idx = self.cumulative_count
                label_cn = det.get("label_cn", "?")
                conf = det.get("conf", 0)
                x1, y1 = int(det["x1"]), int(det["y1"])
                x2, y2 = int(det["x2"]), int(det["y2"])
                coord_str = f"({x1},{y1},{x2},{y2})"
                tag = det.get("label", "")
                self.p3_tree.insert(
                    "", "end",
                    values=(idx, label_cn, f"{conf:.2%}", coord_str),
                    tags=(tag,),
                )
                # Store for summary
                self.history_detections.append({
                    "label": det.get("label", ""),
                    "conf": conf,
                })

        # Trim to keep max 20 rows (delete oldest from top)
        children = self.p3_tree.get_children()
        while len(children) > 20:
            self.p3_tree.delete(children[0])
            children = self.p3_tree.get_children()

        # Keep history list in sync
        while len(self.history_detections) > 20:
            self.history_detections.pop(0)

        # Update summary with cumulative stats (last 20 detections only)
        self._update_panel3_summary(elapsed)

    def _update_panel3_summary(self, elapsed):
        """Update summary area based on current tree contents (max 20)."""
        children = self.p3_tree.get_children()
        if not children:
            self.p3_summary_text.config(text="等待检测...", fg=TEXT_SECONDARY)
            return

        flat_count = 0
        good_count = 0
        max_conf = 0.0
        for item in children:
            vals = self.p3_tree.item(item, "values")
            if len(vals) >= 4:
                label = vals[1]
                conf_str = vals[2]
                if label == "平牙(缺陷)":
                    flat_count += 1
                elif label == "好牙(正常)":
                    good_count += 1
                # Parse confidence
                try:
                    conf_val = float(conf_str.replace("%", "")) / 100.0
                    max_conf = max(max_conf, conf_val)
                except (ValueError, AttributeError):
                    pass

        total = flat_count + good_count
        self.p3_summary_text.config(
            text=(
                f"累计检测 {self.cumulative_count} 次 | 显示最近 {len(children)} 条\n"
                f"  平牙(缺陷): {flat_count}  好牙(正常): {good_count}\n"
                f"  最高置信度: {max_conf:.2%}\n"
                f"  本次耗时: {elapsed:.1f}s"
            ),
            fg=TEXT_PRIMARY,
        )

    # ==================================================================
    # Drawing
    # ==================================================================

    @staticmethod
    def _draw_boxes(image_bgr, boxes):
        """Draw detection bounding boxes. Returns new image."""
        result = image_bgr.copy()
        # flat=green, good=blue — thick lines for visibility on any background
        colors = {"flat": (0, 255, 0), "good": (255, 0, 0)}
        for box in boxes:
            x1, y1 = int(box["x1"]), int(box["y1"])
            x2, y2 = int(box["x2"]), int(box["y2"])
            label = box.get("label", "unknown")
            label_cn = box.get("label_cn", label)
            conf = box.get("conf", 0.0)
            color = colors.get(label, (255, 255, 0))

            # Thicker box (3 px) for high visibility
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 3)
            text = f"{label_cn} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            # Text background
            cv2.rectangle(result, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                result, text, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2,
            )
        return result

    # ==================================================================
    # Cleanup
    # ==================================================================

    def _on_close(self):
        """Handle window close."""
        self.camera_running = False
        if self.camera:
            self.camera.release()
        self.root.destroy()

    # ==================================================================
    # Run
    # ==================================================================

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = DefectApp()
    app.run()
