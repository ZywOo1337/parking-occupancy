import queue
import threading
import tkinter as tk
from dataclasses import dataclass, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from .detector import Parameters, Slot, detect
from .storage import (
    FREE_COLOR, OCCUPIED_COLOR, annotate, load_config, read_image, save_config, validate_slots,
)
from .workflow import ROOT, export_batch, export_one, image_paths, sample_groups


@dataclass(frozen=True)
class Source:
    path: Path
    group: str | None = None


class ParkingApp:
    def __init__(self, root):
        self.root = root
        self.image = self.original = self.result = self.marked = None
        self.sources = []
        self.index = 0
        self.groups = {}
        self.active_group = None
        self.scene, self.slots = "自定义", []
        self.capture = self.video_job = self.update_job = None
        self.frame = 0
        self.editing = False
        self.draft = []
        self.transform = None
        self.photos = []
        self.batch_messages = queue.Queue()

        defaults = Parameters()
        self.binary = tk.DoubleVar(value=defaults.binary_threshold)
        self.kernel = tk.DoubleVar(value=(defaults.morphology_size - 1) // 2)
        self.occupancy = tk.DoubleVar(value=defaults.occupancy_threshold * 100)
        self.param_labels = [tk.StringVar() for _ in range(3)]
        self.stats = [tk.StringVar(value="—") for _ in range(4)]
        self.free_ids = tk.StringVar(value="空闲编号  —")
        self.view = tk.StringVar(value="结果")
        self.shape = tk.StringVar(value="四边形")
        self.position = tk.StringVar(value="尚未打开素材")
        self.status = tk.StringVar(value="打开图片，或从「教师素材」载入样例与车位配置。")
        self.config_info = tk.StringVar()
        self.edit_help = tk.StringVar(value="在原图上添加车位，已有配置可直接加载。")

        root.title("固定机位停车场车位占用检测与空闲统计")
        root.geometry(f"{min(1400, root.winfo_screenwidth() - 48)}x"
                      f"{min(900, root.winfo_screenheight() - 86)}")
        root.minsize(980, 620)
        root.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.build_ui()
        self.update_param_labels()
        self.refresh()
        root.bind("<Escape>", lambda _: self.cancel_edit())
        root.protocol("WM_DELETE_WINDOW", self.close)

    def build_ui(self):
        style = ttk.Style(self.root)
        style.configure("Treeview", rowheight=24)
        base = ttk.Frame(self.root, padding=(12, 8))
        base.pack(fill="both", expand=True)

        header = ttk.Frame(base)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="固定机位停车场", font=("Microsoft YaHei UI", 16, "bold")).pack(side="left")
        ttk.Label(header, text="车位占用检测与空闲统计").pack(side="left", padx=12)
        ttk.Label(header, text="传统图像处理").pack(side="right")

        toolbar = ttk.Frame(base)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Button(toolbar, text="打开图片…", command=self.open_images).pack(side="left", padx=(0, 5))
        ttk.Button(toolbar, text="打开图片文件夹…", command=self.open_folder).pack(side="left", padx=5)
        ttk.Button(toolbar, text="打开视频…", command=self.open_video).pack(side="left", padx=5)
        menu_button = ttk.Menubutton(toolbar, text="教师素材")
        menu = tk.Menu(menu_button, tearoff=False)
        menu.add_command(label="全部 10 张（含两套配置）", command=self.open_samples)
        for key in ("A", "B"):
            menu.add_command(label=f"场景 {key}（含配置）", command=lambda name=key: self.open_samples(name))
        menu_button.configure(menu=menu)
        menu_button.pack(side="left", padx=5)
        self.batch_button = ttk.Button(toolbar, text="批量导出教师素材…", command=self.start_batch)
        self.batch_button.pack(side="right")
        ttk.Button(toolbar, text="导出当前…", command=self.export_current).pack(side="right", padx=5)

        ttk.Separator(base).pack(fill="x", side="bottom")
        ttk.Label(base, textvariable=self.status, anchor="w", padding=(0, 5)).pack(fill="x", side="bottom")
        body = ttk.Frame(base)
        body.pack(fill="both", expand=True, pady=(0, 6))
        right = ttk.Frame(body, width=360)
        right.pack(side="right", fill="y", padx=(10, 0))
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)

        views = ttk.Frame(left)
        views.pack(fill="x", pady=(0, 5))
        for label, value in (("检测标注", "结果"), ("原始画面", "原图"), ("中间结果", "二值图")):
            ttk.Radiobutton(views, text=label, value=value, variable=self.view,
                            style="Toolbutton", command=self.change_view).pack(side="left", padx=(0, 4))
        for label, color in (("空闲", FREE_COLOR), ("占用", OCCUPIED_COLOR)):
            tk.Label(views, text=label, bg=color, fg="#17222d", padx=7).pack(side="right", padx=3)

        self.canvas = tk.Canvas(left, bg="#17222d", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.render())
        self.canvas.bind("<Button-1>", self.canvas_click)
        navigation = ttk.Frame(left)
        navigation.pack(fill="x", pady=(5, 0))
        self.previous = ttk.Button(navigation, text="上一张", command=lambda: self.select(self.index - 1))
        self.previous.pack(side="left")
        self.next = ttk.Button(navigation, text="下一张", command=lambda: self.select(self.index + 1))
        self.next.pack(side="left", padx=4)
        self.play = ttk.Button(navigation, text="播放", command=self.toggle_video)
        self.next_frame = ttk.Button(navigation, text="下一帧", command=self.step_video)
        self.position_label = ttk.Label(navigation, textvariable=self.position)
        self.position_label.pack(side="left", padx=7)

        stats = ttk.LabelFrame(right, text="当前画面统计", padding=(6, 3))
        stats.pack(fill="x")
        for col, (label, value) in enumerate(zip(("总车位", "已占用", "空闲", "占用率"), self.stats)):
            stats.columnconfigure(col, weight=1, uniform="stats")
            ttk.Label(stats, text=label, anchor="center").grid(row=0, column=col, sticky="ew", padx=4)
            ttk.Label(stats, textvariable=value, font=("Microsoft YaHei UI", 14, "bold"), anchor="center").grid(
                row=1, column=col, sticky="ew")
        ttk.Label(stats, textvariable=self.free_ids, wraplength=320).grid(
            row=2, column=0, columnspan=4, sticky="w", pady=(3, 0))

        config = ttk.LabelFrame(right, text="车位配置", padding=(6, 3))
        config.pack(fill="x", pady=(6, 0))
        ttk.Label(config, textvariable=self.config_info).pack(anchor="w", pady=(0, 3))
        config_files = ttk.Frame(config)
        config_files.pack(fill="x")
        ttk.Button(config_files, text="加载…", command=self.open_config).pack(side="left")
        ttk.Button(config_files, text="保存…", command=self.write_config).pack(side="left", padx=5)
        ttk.Button(config_files, text="清空车位", command=self.clear_slots).pack(side="left")
        edits = ttk.Frame(config)
        edits.pack(fill="x", pady=4)
        ttk.Combobox(edits, textvariable=self.shape, state="readonly", width=6,
                     values=("四边形", "矩形")).pack(side="left")
        self.edit_button = ttk.Button(edits, text="添加车位", command=self.toggle_edit)
        self.edit_button.pack(side="left", padx=5)
        ttk.Button(edits, text="删除所选", command=self.remove_slot).pack(side="left")
        ttk.Label(config, textvariable=self.edit_help, wraplength=325).pack(anchor="w")

        params = ttk.LabelFrame(right, text="检测参数", padding=(6, 3))
        params.pack(fill="x", pady=(6, 0))
        params.columnconfigure(1, weight=1)
        controls = (("冷色差阈值", self.binary, 1, 25), ("闭运算核", self.kernel, 0, 7),
                    ("占用阈值", self.occupancy, 1, 60))
        for row, (label, var, low, high) in enumerate(controls):
            ttk.Label(params, text=label).grid(row=row, column=0, sticky="w")
            ttk.Scale(params, variable=var, from_=low, to=high,
                      command=self.parameters_changed).grid(row=row, column=1, sticky="ew", padx=8)
            ttk.Label(params, textvariable=self.param_labels[row], width=7).grid(row=row, column=2, sticky="e")
        ttk.Label(params, text="特征白色面积占比达到占用阈值即判占用。", wraplength=320).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(3, 2))
        ttk.Button(params, text="恢复默认参数", command=self.reset_parameters).grid(
            row=4, column=0, columnspan=3, sticky="w")

        table = ttk.LabelFrame(right, text="车位明细", padding=(5, 4))
        table.pack(fill="both", expand=True, pady=(6, 0))
        self.table = ttk.Treeview(table, columns=("id", "state", "score"), show="headings",
                                  height=4, selectmode="browse")
        for col, title in (("id", "编号"), ("state", "状态"), ("score", "特征白色比例")):
            self.table.heading(col, text=title)
            self.table.column(col, width=106, minwidth=75, anchor="center")
        self.table.tag_configure("free", foreground="#13704b")
        self.table.tag_configure("occupied", foreground="#a32232")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.highlight_slot)

    def guard(self, title, action):
        try:
            return action()
        except (OSError, ValueError, cv2.error) as exc:
            messagebox.showerror(title, str(exc), parent=self.root)

    def open_images(self):
        paths = filedialog.askopenfilenames(parent=self.root, title="选择停车场图片", filetypes=(
            ("图片", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")))
        if paths:
            self.guard("图片打开失败", lambda: self.load_sources([Source(Path(p)) for p in paths]))

    def open_folder(self):
        path = filedialog.askdirectory(parent=self.root, title="选择同一机位的图片文件夹")
        if path:
            self.guard("文件夹打开失败", lambda: self.load_sources([Source(p) for p in image_paths(Path(path))]))

    def open_samples(self, key=None):
        def load():
            groups = {g.folder: g for g in sample_groups(key)}
            self.load_sources([Source(p, name) for name, group in groups.items() for p in group.images], groups)
        self.guard("教师素材打开失败", load)

    def load_sources(self, sources, groups=None):
        if not sources:
            raise ValueError("该文件夹没有找到支持的图片。")
        image = read_image(sources[0].path)
        self.stop_video()
        self.groups = groups or {}
        self.active_group = None
        self.sources = sources
        self.show_source(0, image)

    def select(self, index):
        if 0 <= index < len(self.sources):
            def select_source():
                self.show_source(index, read_image(self.sources[index].path))
            self.guard("图片打开失败", select_source)

    def show_source(self, index, image):
        source = self.sources[index]
        if source.group != self.active_group:
            self.remember_config()
            group = self.groups[source.group]
            self.scene, self.slots = group.scene, group.slots.copy()
            self.active_group = source.group
        self.index = index
        self.status.set("已打开图片并复用当前车位配置。" if self.slots else "已打开图片。请加载配置或在原图上添加车位。")
        self.set_image(image)
        self.position.set(f"{index + 1}/{len(self.sources)}   {source.path.name}")
        self.previous.configure(state="normal" if index > 0 else "disabled")
        self.next.configure(state="normal" if index + 1 < len(self.sources) else "disabled")

    def remember_config(self):
        if self.active_group is not None:
            group = self.groups[self.active_group]
            self.groups[self.active_group] = replace(group, scene=self.scene, slots=self.slots.copy())

    def set_image(self, image):
        if self.editing:
            self.cancel_edit(render=False)
        self.image = image
        self.original = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self.refresh()

    def open_config(self):
        filename = filedialog.askopenfilename(parent=self.root, title="加载车位配置", initialdir=ROOT / "configs",
                                              filetypes=(("车位配置", "*.json"), ("所有文件", "*.*")))
        if filename:
            def load():
                self.scene, self.slots = load_config(Path(filename))
                self.cancel_edit(render=False)
                self.refresh()
                self.status.set(f"已加载 {Path(filename).name}，共 {len(self.slots)} 个车位。")
            self.guard("加载配置失败", load)

    def write_config(self):
        if not self.slots:
            self.status.set("请先添加至少一个车位，再保存配置。")
            return
        filename = filedialog.asksaveasfilename(parent=self.root, title="保存车位配置", defaultextension=".json",
                                               initialfile="车位配置.json", filetypes=(("车位配置", "*.json"),))
        if filename:
            def save():
                save_config(Path(filename), self.scene, self.slots)
                self.status.set(f"已保存车位配置  {filename}")
            self.guard("保存配置失败", save)

    def clear_slots(self):
        if self.slots and messagebox.askyesno("清空当前配置", "清空当前画面中的所有车位？", parent=self.root):
            self.slots.clear()
            self.refresh()
            self.status.set("当前车位已清空，可重新设置或加载配置。")

    def remove_slot(self):
        selected = self.table.selection()
        if selected:
            key = selected[0]
            self.slots = [slot for slot in self.slots if slot.id != key]
            self.refresh()
            self.status.set(f"已删除车位 {key}。")
        else:
            self.status.set("请在车位明细中选择要删除的车位。")

    def toggle_edit(self):
        if self.editing:
            self.cancel_edit()
            return
        if self.image is None:
            self.status.set("请先打开一张参考图片或视频画面。")
            return
        self.pause_video()
        self.editing = True
        self.edit_shape = self.shape.get()
        self.draft.clear()
        self.view.set("原图")
        self.edit_button.configure(text="结束添加")
        self.edit_help.set("点击两个对角。Esc 结束。" if self.edit_shape == "矩形"
                           else "沿边界顺时针或逆时针点四个角。Esc 结束。")
        self.render()

    def cancel_edit(self, render=True):
        if not self.editing:
            return
        self.editing = False
        self.draft.clear()
        self.edit_button.configure(text="添加车位")
        self.edit_help.set("在原图上添加车位，已有配置可直接加载。")
        if render:
            self.render()

    def canvas_click(self, event):
        if not self.editing or not self.transform:
            return
        x0, y0, width, height = self.transform
        x, y = (event.x - x0) / (width - 1), (event.y - y0) / (height - 1)
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return
        self.draft.append((x, y))
        corners = 2 if self.edit_shape == "矩形" else 4
        if len(self.draft) < corners:
            self.status.set(f"已选 {len(self.draft)}/{corners} 个点。")
            self.render()
            return
        points = tuple(self.draft)
        if corners == 2:
            (x1, y1), (x2, y2) = points
            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            points = ((left, top), (right, top), (right, bottom), (left, bottom))
        used = {slot.id for slot in self.slots}
        key = next(f"P{n}" for n in range(1, len(used) + 2) if f"P{n}" not in used)
        new_slots = self.slots + [Slot(key, points)]
        self.draft.clear()
        try:
            validate_slots(new_slots)
        except ValueError as exc:
            self.status.set(f"车位区域无效，请重新选点。{exc}")
            self.render()
            return
        self.slots = new_slots
        self.refresh()
        self.status.set(f"已添加 {key}。可继续添加，或点击「结束添加」。")

    def parameters(self):
        return Parameters(binary_threshold=round(self.binary.get()),
                          morphology_size=2 * round(self.kernel.get()) + 1,
                          occupancy_threshold=round(self.occupancy.get()) / 100)

    def update_param_labels(self):
        params = self.parameters()
        for text, var in zip((str(params.binary_threshold), f"{params.morphology_size} × {params.morphology_size}",
                              f"{params.occupancy_threshold:.0%}"), self.param_labels):
            var.set(text)

    def parameters_changed(self, _=None):
        self.update_param_labels()
        if self.update_job is not None:
            self.root.after_cancel(self.update_job)
        self.update_job = self.root.after(100, self.refresh)

    def reset_parameters(self):
        defaults = Parameters()
        self.binary.set(defaults.binary_threshold)
        self.kernel.set((defaults.morphology_size - 1) // 2)
        self.occupancy.set(defaults.occupancy_threshold * 100)
        self.update_param_labels()
        self.refresh()
        self.status.set("已恢复默认参数。")

    def refresh(self):
        if self.update_job is not None:
            self.root.after_cancel(self.update_job)
            self.update_job = None
        self.result = self.marked = None
        if self.image is not None and self.slots:
            try:
                self.result = detect(self.image, self.slots, self.parameters())
            except (ValueError, cv2.error) as exc:
                self.status.set(f"检测失败  {exc}")
        results = self.result.slots if self.result else []
        occupied = sum(slot.occupied for slot in results)
        free = [slot.id for slot in results if not slot.occupied]
        rate = f"{occupied / len(results):.1%}" if results else "—"
        for var, value in zip(self.stats, (len(self.slots), occupied if results else "—",
                                          len(free) if results else "—", rate)):
            var.set(value)
        self.free_ids.set("空闲编号  " + ("、".join(free) if free else "无" if results else "—"))
        self.config_info.set(f"场景 {self.scene}  ·  已配置 {len(self.slots)} 个车位")
        old_selection = self.table.selection()
        self.table.delete(*self.table.get_children())
        if results:
            for slot in results:
                state, tag = ("占用", "occupied") if slot.occupied else ("空闲", "free")
                self.table.insert("", "end", iid=slot.id, values=(slot.id, state, f"{slot.score:.1%}"), tags=(tag,))
        else:
            for slot in self.slots:
                self.table.insert("", "end", iid=slot.id, values=(slot.id, "待检测", "—"))
        if old_selection and self.table.exists(old_selection[0]):
            self.table.selection_set(old_selection[0])
        if self.capture is None:
            self.previous.configure(state="normal" if self.index > 0 and self.sources else "disabled")
            self.next.configure(state="normal" if self.index + 1 < len(self.sources) else "disabled")
        self.render()

    def change_view(self):
        if self.view.get() != "原图":
            self.cancel_edit(render=False)
        self.render()

    def highlight_slot(self, _):
        if self.editing:
            self.render()

    def render(self):
        canvas = self.canvas
        canvas.delete("all")
        self.photos.clear()
        self.transform = None
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 60 or height < 60:
            return
        view = self.view.get()
        if self.original is None or (view == "二值图" and self.result is None):
            hint = "打开停车场图片或选择教师素材" if self.original is None else "配置车位后可查看形态学处理前后的二值图"
            canvas.create_text(width / 2, height / 2, text=hint, fill="#d9e3eb", font=("Microsoft YaHei UI", 13))
            return
        if view == "二值图":
            size = (width - 24) // 2
            for i, (title, binary) in enumerate((("阈值处理后 · 形态学前", self.result.binary_before),
                                                  ("闭运算与开运算后", self.result.binary_after))):
                x = 8 + i * (size + 8)
                _, top, _, _ = self.place_image(Image.fromarray(binary), x, 35, size, height - 44,
                                                 Image.Resampling.NEAREST)
                canvas.create_text(x + size / 2, top - 14, text=title, fill="white")
            return
        picture = self.original
        if view == "结果" and self.result:
            if self.marked is None:
                self.marked = annotate(self.image, self.result.slots)
            picture = self.marked
        self.transform = self.place_image(picture, 5, 5, width - 10, height - 10, Image.Resampling.LANCZOS)
        if view == "原图" and self.editing:
            self.draw_slots()
        elif view == "结果" and self.result is None:
            canvas.create_text(width / 2, 17, text="请先加载或设置车位配置", fill="white")

    def place_image(self, picture, x, y, width, height, resample):
        ratio = min(width / picture.width, height / picture.height)
        w, h = max(2, round(picture.width * ratio)), max(2, round(picture.height * ratio))
        x, y = x + (width - w) // 2, y + (height - h) // 2
        photo = ImageTk.PhotoImage(picture.resize((w, h), resample))
        self.photos.append(photo)
        self.canvas.create_image(x, y, anchor="nw", image=photo)
        return x, y, w, h

    def draw_slots(self):
        x, y, w, h = self.transform
        selected = self.table.selection()
        for slot in self.slots:
            points = [(x + px * (w - 1), y + py * (h - 1)) for px, py in slot.points]
            color = "#ffe16f" if selected and selected[0] == slot.id else "#69d8ff"
            self.canvas.create_polygon(points, outline=color, width=2, fill="")
            self.canvas.create_text(sum(px for px, _ in points) / 4, min(py for _, py in points) + 9,
                                    text=slot.id, fill=color, font=("Microsoft YaHei UI", 10, "bold"))
        for px, py in self.draft:
            self.canvas.create_oval(x + px * (w - 1) - 4, y + py * (h - 1) - 4,
                                    x + px * (w - 1) + 4, y + py * (h - 1) + 4, fill="#ffe16f", outline="")

    def open_video(self):
        filename = filedialog.askopenfilename(parent=self.root, title="选择同一机位的视频", filetypes=(
            ("视频", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("所有文件", "*.*")))
        if not filename:
            return
        path = Path(filename)
        capture = cv2.VideoCapture(str(path))
        ok, image = capture.read()
        if not ok:
            capture.release()
            messagebox.showerror("视频打开失败", f"无法读取视频或解码第一帧。\n{path}", parent=self.root)
            return
        self.stop_video()
        self.remember_config()
        self.active_group = None
        self.sources = []
        self.capture, self.video_path, self.frame = capture, path, 1
        self.previous.pack_forget()
        self.next.pack_forget()
        self.play.pack(side="left", before=self.position_label)
        self.next_frame.pack(side="left", before=self.position_label, padx=4)
        self.play.configure(state="normal")
        self.next_frame.configure(state="normal")
        self.position.set(f"第 1 帧   {path.name}")
        self.set_image(image)
        self.status.set("视频已打开并沿用当前配置。" if self.slots else "视频已打开，请设置或加载同机位的车位配置。")

    def step_video(self):
        if self.capture is None:
            return False
        ok, image = self.capture.read()
        if not ok:
            self.status.set("视频已播放至末尾，或后续帧无法解码。")
            self.pause_video()
            self.play.configure(state="disabled")
            self.next_frame.configure(state="disabled")
            return False
        self.frame += 1
        self.position.set(f"第 {self.frame} 帧   {self.video_path.name}")
        self.set_image(image)
        return True

    def toggle_video(self):
        if self.video_job is not None:
            self.pause_video()
        elif self.capture is not None:
            self.play.configure(text="暂停")
            self.play_next_frame()

    def play_next_frame(self):
        self.video_job = None
        if self.step_video():
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.video_job = self.root.after(max(1, round(1000 / (fps if 0 < fps <= 120 else 25))),
                                             self.play_next_frame)

    def pause_video(self):
        if self.video_job is not None:
            self.root.after_cancel(self.video_job)
            self.video_job = None
        self.play.configure(text="播放")

    def stop_video(self):
        if self.capture is not None:
            self.pause_video()
            self.capture.release()
            self.capture = None
            self.play.pack_forget()
            self.next_frame.pack_forget()
            self.previous.pack(side="left", before=self.position_label)
            self.next.pack(side="left", before=self.position_label, padx=4)

    def export_current(self):
        self.pause_video()
        self.refresh()
        if self.result is None:
            messagebox.showinfo("导出当前", "请打开素材并设置或加载车位配置后再导出。", parent=self.root)
            return
        path = self.video_path if self.capture is not None else self.sources[self.index].path
        name = path.stem if self.capture is None else f"{path.stem}_第{self.frame}帧"
        source = path.name if self.capture is None else f"{path.name} 第{self.frame}帧"
        folder = filedialog.askdirectory(parent=self.root, title="选择导出目录")
        if folder:
            def export():
                export_one(Path(folder), name, self.scene, source, self.image, self.result, self.parameters())
                self.status.set(f"已导出当前标注图与 CSV 到  {folder}")
            self.guard("导出失败", export)

    def start_batch(self):
        self.pause_video()
        groups = self.guard("读取教师素材失败", sample_groups)
        if groups is None:
            return
        folder = filedialog.askdirectory(parent=self.root, title="选择 10 张教师素材的导出目录")
        if not folder:
            return
        params = self.parameters()
        self.batch_button.configure(state="disabled")
        self.status.set("正在用当前参数及两套教师场景配置批量导出…")

        def export():
            try:
                export_batch(Path(folder), groups, params,
                             lambda done, total, name: self.batch_messages.put(("progress", f"{done}/{total}  {name}")))
            except (OSError, ValueError, cv2.error) as exc:
                self.batch_messages.put(("error", str(exc)))
            else:
                self.batch_messages.put(("done", f"已导出 10 张标注图、逐图 CSV 和汇总 CSV 到  {folder}"))

        threading.Thread(target=export, daemon=True).start()
        self.root.after(80, self.poll_batch)

    def poll_batch(self):
        while not self.batch_messages.empty():
            kind, value = self.batch_messages.get_nowait()
            self.status.set(value)
            if kind != "progress":
                self.batch_button.configure(state="normal")
                if kind == "error":
                    messagebox.showerror("批量导出失败", value, parent=self.root)
                return
        self.root.after(80, self.poll_batch)

    def close(self):
        self.stop_video()
        self.root.destroy()
