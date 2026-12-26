"""Per-frame fit inspection in original camera space. No second image inference."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json

import numpy as np

from desktop import workflow as wf


def stats(errors):
    valid = np.isfinite(errors)
    if not valid.any():
        return dict(measured=0, median_px=None, p95_px=None, max_px=None)
    values = errors[valid]
    return dict(measured=len(values), median_px=float(np.median(values)),
                p95_px=float(np.percentile(values,95)), max_px=float(values.max()))


def px(x):
    return f"{x:.2f}" if x is not None and np.isfinite(x) else "—"


@dataclass
class Review:
    offset: int
    times: np.ndarray
    shots: np.ndarray
    valid: np.ndarray
    filled: np.ndarray
    errors: np.ndarray
    baseline: np.ndarray | None
    width: int
    height: int

    def state(self, index):
        if not self.valid[index]:
            return "未检测"
        if self.filled[index]:
            return "插值帧"
        return "已测量" if np.isfinite(self.errors[index]) else "无观测"

    def order(self, kind):
        if kind=="缺失与无观测":
            return np.flatnonzero(~np.isfinite(self.errors))
        values = self.errors
        if kind=="误差增幅" and self.baseline is not None:
            values = values - self.baseline
            ids = np.flatnonzero(np.isfinite(values) & (values > 0))
        else:
            ids = np.flatnonzero(np.isfinite(values))
        return ids[np.argsort(-values[ids],kind="stable")]

    def summary(self):
        result = dict(schema=1, source_size=[self.width,self.height],
                      comparison="median landmark reprojection residual per observed frame (source px)",
                      frames=len(self.errors), timeline_frames_1based=[self.offset+1,self.offset+len(self.errors)],
                      valid=int(self.valid.sum()), interpolated=int(self.filled.sum()), current=stats(self.errors))
        if self.baseline is not None:
            common = np.isfinite(self.errors) & np.isfinite(self.baseline)
            result["initial"] = stats(self.baseline)
            result["comparable"] = int(common.sum())
            result["increased"] = int((self.errors[common] > self.baseline[common]).sum())
        return result

    def export(self, path, name, progress):
        n = len(self.errors)
        with wf.publish(path, name+"_质检") as (folder, final):
            (folder/"quality.json").write_text(json.dumps(self.summary(), indent=2, allow_nan=False), "utf8")
            with (folder/"quality.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["时间线帧号","镜头序号","结果时间戳_秒","状态","当前中位误差_px",
                                 "初始中位误差_px","变化_px"])
                def cell(v):
                    return f"{v:.8f}" if np.isfinite(v) else ""
                for i,value in enumerate(self.errors):
                    if i%256 == 0:
                        progress(i,n,"导出逐帧质检")
                    before = np.nan if self.baseline is None else self.baseline[i]
                    writer.writerow([self.offset+i+1,int(self.shots[i])+1,f"{self.times[i]:.9f}",self.state(i),
                                     cell(value), cell(before),cell(value-before)])
            progress(n,n,"逐帧质检已写入")
        return final


def measure(engine, take, original, offset, progress):
    """Measure all available observed frames in the analyzed range. Ignore creative edits."""
    if take.meta.get("edited") or take.meta.get("retargeted"):
        raise ValueError("请打开迁移、镜像或表情编辑前的三维分析结果进行质检")
    if original is not None and ((len(original),original.width,original.height) !=
                                 (len(take),take.width,take.height) or
                                 any(not np.array_equal(getattr(take,k),getattr(original,k))
                                     for k in ("times","shots","points","sigmas"))):
        raise ValueError("初始解与当前表演的时间轴或观测不一致，无法对比")
    total = len(take)*(2 if original is not None else 1)
    def inspect(item, start, label):
        return engine.reprojection_errors(item,progress=lambda i,n,_:progress(i+start,total,label))
    errors = inspect(take,0,"核对当前三维解与关键点")
    baseline = None if original is None else inspect(original,len(take),"核对初始解与关键点")
    return Review(offset, take.times.copy(),take.shots.copy(),take.valid.copy(),
                  take.interpolated.copy(),errors,baseline,take.width,take.height)


def show(app, data):
    import tkinter as tk
    from tkinter import ttk
    from desktop import components as ui
    pop = app.dialog("逐帧质检 · 原始观测")
    summary = data.summary()
    stat = summary["current"]
    n = len(data.errors)
    ui.label(pop, "逐帧质检", size=14, bold=True).pack(fill="x")
    ui.label(pop, "分析结果与可见关键点的重投影误差  ·  像素越小，投影越接近观测",
             fg=ui.SUB).pack(fill="x",pady=(1,8))
    top = tk.Frame(pop,bg=ui.PANEL)
    top.pack(fill="x")
    for i,(name,value) in enumerate((("可测帧",f"{stat['measured']} / {n}"),
            ("中位数",px(stat["median_px"])),("P95",px(stat["p95_px"])),("最大值",px(stat["max_px"])))):
        top.columnconfigure(i,weight=1,uniform="data")
        group=tk.Frame(top,bg=ui.BG,padx=9,pady=6)
        group.grid(row=0,column=i,sticky="ew",padx=(0 if not i else 5,0))
        ui.label(group,name,size=8,fg=ui.SUB).pack(fill="x")
        ui.label(group,value,size=11,mono=True,bold=True,fg=ui.ACCENT).pack(fill="x")
    chart=tk.Canvas(pop,width=ui.pixels(pop,520),height=ui.pixels(pop,72),
                    highlightthickness=0,background=ui.BG,cursor="hand2")
    chart.pack(fill="x",pady=(8,3))
    cursor = tk.StringVar(pop)
    compare = tk.BooleanVar(pop, value=not stat["measured"])
    scale_label = tk.StringVar(pop)
    current = max(0,min(n-1,app.frame-data.offset))
    def focus(i):
        nonlocal current
        current = max(0,min(n-1,int(i)))
        w,h = chart.winfo_width(),chart.winfo_height()
        chart.delete("cursor")
        x = (current+.5)*w/n
        chart.create_line(x,1,x,h-1,fill=ui.TEXT,tags="cursor")
        text = f"第 {current+data.offset+1} 帧   ·   {data.state(current)}   ·   当前 {px(data.errors[current])} px"
        if data.baseline is not None:
            text+=f"   ·   初始 {px(data.baseline[current])} px"
        cursor.set(text)
    def draw(event=None):
        chart.delete("all")
        w,h = chart.winfo_width(),chart.winfo_height()
        if w<=1 or h<=1:
            return
        bins = min(n,max(1,w//2))
        edges = np.arange(bins)*n//bins
        previous = data.baseline if compare.get() else None
        top = max(stat["max_px"] or 0, (summary.get("initial",{}).get("max_px") or 0)
                  if previous is not None else 0)
        scale_label.set("0 – "+px(top)+" px" if top else "")
        scale = max(1e-7, top)
        for y in (h//4,h//2,h*3//4):
            chart.create_line(0,y,w,y,fill=ui.PANEL)
        for cut in np.unique((np.flatnonzero(np.diff(data.shots))+1)*w//n):
            chart.create_line(int(cut),0,int(cut),h,fill=ui.BLUE,dash=(2,4))
        for values,color in ((previous,ui.MUTED),(data.errors,ui.ACCENT)):
            if values is None:
                continue
            peaks = np.fmax.reduceat(values,edges)
            coords=[]
            for j,p in enumerate(peaks):
                x = w*(j+.5)/bins
                if np.isfinite(p):
                    coords.extend((x,h-5-p/scale*(h-11)))
                else:
                    if len(coords)>=4:
                        chart.create_line(*coords,fill=color,width=2 if color==ui.ACCENT else 1)
                    if len(coords)==2:
                        chart.create_oval(coords[0]-1,coords[1]-1,coords[0]+1,coords[1]+1,fill=color)
                    coords=[]
            if len(coords)>=4:
                chart.create_line(*coords,fill=color,width=2 if color==ui.ACCENT else 1)
            if len(coords)==2:
                chart.create_oval(coords[0]-1,coords[1]-1,coords[0]+1,coords[1]+1,fill=color)
        for j in np.flatnonzero(np.logical_or.reduceat(~np.isfinite(data.errors),edges)):
            chart.create_rectangle(j*w/bins,h-3,(j+1)*w/bins,h,fill=ui.WARN,outline="")
        focus(current)
    chart.bind("<Configure>",draw)
    def choose(event):
        focus(event.x*n/max(1,chart.winfo_width()))
        item = str(current)
        if tree.exists(item):
            tree.selection_set(item)
            tree.see(item)
        elif tree.selection():
            tree.selection_remove(*tree.selection())
    chart.bind("<Button-1>",choose)
    chart.bind("<B1-Motion>",choose)
    ui.label(pop,textvariable=cursor,fg=ui.SUB,size=9).pack(fill="x",pady=(0,5))
    bar=tk.Frame(pop,bg=ui.PANEL)
    bar.pack(fill="x")
    view=tk.StringVar(pop, "误差最大" if stat["measured"] else "缺失与无观测")
    count=tk.StringVar(pop)
    modes=["误差最大","缺失与无观测"]
    if data.baseline is not None:
        modes.insert(1,"误差增幅")
    wrap=tk.Frame(pop,bg=ui.PANEL)
    wrap.pack(fill="x",pady=(5,4))
    style = ttk.Style(pop)
    style.configure("Fit.Treeview", background=ui.BG, fieldbackground=ui.BG, foreground=ui.TEXT,
                    bordercolor=ui.LINE, lightcolor=ui.LINE, darkcolor=ui.LINE,
                    font=(ui.FONT,9), rowheight=ui.pixels(pop,23))
    style.map("Fit.Treeview",background=[("selected",ui.DEEP)],foreground=[("selected",ui.ACCENT)])
    style.configure("Fit.Treeview.Heading",background=ui.SOFT,foreground=ui.SUB,relief="flat",
                    font=(ui.FONT,8),bordercolor=ui.LINE,lightcolor=ui.SOFT,darkcolor=ui.SOFT)
    style.map("Fit.Treeview.Heading",background=[("active",ui.SOFT)])
    tree=ttk.Treeview(wrap,style="Fit.Treeview",columns=("frame","shot","state","after","before","delta"),
                      show="headings",height=5,selectmode="browse")
    for col,title,width in zip(tree["columns"],("时间线帧","镜头","观测","当前 px","初始 px","变化 px"),
                               (86,72,90,82,82,82)):
        tree.column(col,width=ui.pixels(pop,width),anchor="center",stretch=True)
        tree.heading(col,text=title,anchor="center")
    def listing():
        ids = data.order(view.get())
        tree.delete(*tree.get_children())
        count.set(f"列出前 {min(80,len(ids))} 帧  /  共 {len(ids)} 帧")
        for i in ids[:80]:
            before=np.nan if data.baseline is None else data.baseline[i]
            delta=data.errors[i]-before
            tree.insert("","end",iid=str(i),values=(data.offset+i+1,int(data.shots[i])+1,
                        data.state(i),px(data.errors[i]),px(before),f"{delta:+.2f}" if np.isfinite(delta) else "—"))
        if len(ids):
            tree.selection_set(str(ids[0]))
            focus(ids[0])
    ui.combo(bar,view,modes,listing,width=14).pack(side="left")
    if data.baseline is not None:
        ttk.Checkbutton(bar,text="叠加初始解",variable=compare,command=draw).pack(side="left",padx=8)
    ui.label(bar,textvariable=scale_label,fg=ui.ACCENT,size=8,mono=True).pack(side="left",padx=4)
    ui.label(bar,textvariable=count,fg=ui.SUB,size=8).pack(side="right")
    scroll=ttk.Scrollbar(wrap,orient="vertical",command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right",fill="y")
    tree.pack(side="left",fill="both",expand=True)
    tree.bind("<<TreeviewSelect>>",lambda e:focus(tree.selection()[0]) if tree.selection() else None)
    listing()
    hint = "玫红线为当前解，蓝线为切镜，橙色为无观测。"
    if data.baseline is not None:
        hint += "叠加时灰线为初始解。"
    ui.label(pop,hint+"\n长片按段显示峰值。误差不含编辑效果，无法判定身份或真实三维精度。",
             fg=ui.SUB,size=8,justify="left").pack(fill="x",pady=(0,9))
    actions=tk.Frame(pop,bg=ui.PANEL)
    actions.pack(fill="x")
    def seek():
        pop.destroy()
        app.seek(data.offset+current)
    def save():
        output,name = app.cfg["output"],app.current_name()
        pop.destroy()
        def complete(path):
            app.last_export = app.last_output = path
            app.status(f"已导出质检 CSV 与 JSON   ·   {path}")
        app.submit("导出逐帧质检",lambda progress:data.export(output,name,progress),complete,
                   app.inspect_fit,publishes=True)
    ui.button(actions,"导出 CSV 与 JSON",save,"accent").pack(side="left")
    ui.button(actions,"定位到所选帧",seek,"primary").pack(side="right")
    ui.button(actions,"关闭",pop.destroy,"subtle").pack(side="right",padx=5)
    tree.bind("<Double-Button-1>",lambda _:seek())
    return pop
