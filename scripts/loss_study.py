"""Thí nghiệm đổi loss (report mục 9): trích số liệu từ notebook Kaggle đã chạy, xuất bảng + biểu đồ.

Nguồn: các notebook `notebooks/dl-segformer_<loss>.ipynb` (output Kaggle đã lưu trong notebook):
  - ô train: log từng 50 iter (loss), val mỗi 2000 iter, dòng đánh giá cuối [kvasir_seg/test], [cvc_clinicdb/all]
  - ô 4b: bảng theo diện tích polyp (Dice, P, R, tỷ lệ diện tích, % lấn/thiếu/hỏng/bỏ sót), 5 ảnh tệ nhất
  - ô analyze_errors: bảng theo diện tích có HD95 trung vị
  - ô 4c: hình 5 ảnh tốt nhất / kém nhất (PNG nhúng trong notebook)

Không cần GPU hay checkpoint. Lần chạy CE 160k (mục 8) lấy metric tổng từ report/tables/segformer_metrics.csv
(tính từ per_image.csv bằng compare_runs.py), vì notebook 160k dùng code cũ chưa in metric theo ảnh.

Giới hạn: notebook không chứa per_image.csv nên không tính được CI của hiệu cặp (cùng ảnh). Thay vào đó dùng
hai lần chạy CE giống hệt cấu hình (CE#1, CE#2; chỉ khác do GPU không tất định) làm thước đo nhiễu giữa các lần chạy.
Khi tải được per_image.csv của 5 lần chạy, chạy compare_runs.py (lệnh ở cuối report mục 9) để có CI cặp.

    python scripts/loss_study.py                    # ra report/tables/loss_*.csv, report/figures/loss/*.png
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

# (khóa, nhãn, notebook). CE#1 và CE#2: cùng cấu hình, chạy 2 lần -> đo nhiễu giữa các lần chạy.
RUNS = [
    ("ce", "CE#1", "notebooks/dl-segformer_ce.ipynb"),
    ("ce2", "CE#2", "notebooks/dl-segformer_ce_2.ipynb"),
    ("dice_bce", "Dice+BCE", "notebooks/dl-segformer_dice_bce.ipynb"),
    ("focal", "Focal", "notebooks/dl-segformer_focal.ipynb"),
    ("tversky", "Tversky", "notebooks/dl-segformer_tversky.ipynb"),
    ("ce160k", "CE 160k", "notebooks/dl-segformer_160k.ipynb"),
]
LOSSES = ["Dice+BCE", "Focal", "Tversky"]
TARGETS = {"kvasir_seg/test": "Kvasir test (trong miền)", "cvc_clinicdb/all": "CVC all (chuyển miền)"}
BINS = ["nhỏ", "vừa", "lớn"]

# Màu: CE là mốc (xám, trung tính); 3 loss thử nghiệm dùng 3 slot đầu của bảng màu phân loại
# (xanh dương, cam, xanh ngọc) -- đã kiểm bằng validate_palette.js --pairs all: CVD ΔE ≥ 12.6, thường ≥ 20.7.
COL = {"CE": "#5c5c5c", "CE#1": "#5c5c5c", "CE#2": "#5c5c5c", "CE 160k": "#9a9a9a",
       "Dice+BCE": "#257de0", "Focal": "#00b894", "Tversky": "#f47230"}
MARK = {"CE": "o", "CE#1": "o", "CE#2": "o", "CE 160k": "D", "Dice+BCE": "s", "Focal": "^", "Tversky": "v"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 110, "savefig.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})


# ----------------------------------------------------------------------------- đọc notebook
def _cell_text(c: dict) -> str:
    t = ""
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream":
            t += "".join(o["text"])
        elif "data" in o and "text/plain" in o["data"]:
            t += "".join(o["data"]["text/plain"])
    return t


def _kv(line: str) -> dict[str, float]:
    return {k: float(v) for k, v in re.findall(r"([A-Za-z_][\w.]*) (-?\d+(?:\.\d+)?(?:e-?\d+)?)", line)}


def _size_table(text: str) -> pd.DataFrame | None:
    lines = text.splitlines()
    for i, l in enumerate(lines):
        m = re.search(r"\btarget\s+size_bin.*", l)
        if m:
            cols = m.group(0).split()
            rows = []
            for r in lines[i + 1:]:
                p = r.split()
                if len(p) != len(cols) or p[0] not in TARGETS:
                    break
                rows.append([p[0], p[1]] + [float(x) for x in p[2:]])
            return pd.DataFrame(rows, columns=cols)
    return None


def _worst(text: str) -> dict[str, list[tuple[str, float, float]]]:
    out, cur = {}, None
    for l in text.splitlines():
        if l.startswith("[Kvasir"):
            cur = "kvasir_seg/test"
        elif l.startswith("[CVC"):
            cur = "cvc_clinicdb/all"
        m = re.search(r"5 ảnh tệ nhất: (.*)", l)
        if m and cur:
            out[cur] = [(n, float(d), float(a)) for n, d, a in
                        re.findall(r"(\S+) \(Dice ([\d.]+), ([\d.]+)%\)", m.group(1))]
    return out


def parse_notebook(path: Path) -> dict:
    nb = json.load(open(path, encoding="utf-8"))
    res = {"train": [], "val": [], "test": {}, "size": None, "size_hd": None, "worst": {}, "images": {}}
    for c in nb["cells"]:
        txt = _cell_text(c)
        src = "".join(c.get("source", ""))
        if "tốt nhất trên val" in txt:
            it = 0
            for l in txt.splitlines():
                m = re.match(r"^iter (\d+)/\d+\s+lr (\S+)\s+loss (\S+)", l)
                if m:
                    it = int(m.group(1))
                    res["train"].append((it, float(m.group(2)), float(m.group(3))))
                elif l.strip().startswith("val aAcc"):
                    res["val"].append({"iter": it, **_kv(l)})
                elif l.startswith("[kvasir_seg/test]") or l.startswith("[cvc_clinicdb/all]"):
                    res["test"][l[1:l.index("]")]] = _kv(l[l.index("]") + 1:])
            m = re.search(r"tốt nhất trên val: mIoU ([\d.]+) tại iter (\d+)", txt)
            res["best_iter"], res["best_val_miou"] = int(m.group(2)), float(m.group(1))
        t = _size_table(txt)
        if t is not None:
            if "hd95_median" in t.columns:
                res["size_hd"] = t
            else:
                res["size"] = t
                res["worst"] = _worst(txt)
        if "N_SHOW" in src:  # ô 4c: thứ tự hình = best5 Kvasir, worst5 Kvasir, best5 CVC, worst5 CVC
            pngs = [o["data"]["image/png"] for o in c.get("outputs", []) if "image/png" in o.get("data", {})]
            for k, name in zip(range(len(pngs)), ["best_kvasir", "worst_kvasir", "best_cvc", "worst_cvc"]):
                res["images"][name] = Image.open(io.BytesIO(base64.b64decode(pngs[k]))).convert("RGB")
    return res


# ----------------------------------------------------------------------------- bảng
def build_tables(P: dict[str, dict], ce160_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for key, label, _ in RUNS:
        r = P[label]
        size = r["size"]
        for tgt in TARGETS:
            t = r["test"].get(tgt, {})
            s = size[size.target == tgt]
            w = s.n / s.n.sum()
            row = {"run": label, "target": tgt, "n": int(s.n.sum()),
                   "best_iter": r["best_iter"], "best_val_mIoU": r["best_val_miou"],
                   "dice_pooled": t.get("fg_Dice"), "iou_pooled": t.get("fg_IoU"),
                   "precision_pooled": t.get("fg_Precision"), "recall_pooled": t.get("fg_Recall"),
                   "mIoU_mmseg": t.get("mIoU"),
                   "dice": t.get("img_Dice"), "iou": t.get("img_IoU"),
                   "precision": t.get("img_Precision"), "recall": t.get("img_Recall"),
                   "hd95_mean": t.get("HD95_mean"), "hd95_median": t.get("HD95_median"),
                   "n_empty_pred": t.get("n_empty_pred"),
                   "fail_pct": float((s.fail_pct * w).sum()), "over_seg_pct": float((s.over_seg_pct * w).sum()),
                   "under_seg_pct": float((s.under_seg_pct * w).sum())}
            rows.append(row)
    m = pd.DataFrame(rows)

    # CE 160k: notebook dùng code cũ (không có metric theo ảnh) -> lấy từ bảng mục 8 (compare_runs.py trên per_image.csv)
    ref = pd.read_csv(ce160_csv)
    for tgt in TARGETS:
        q = ref[ref.target == tgt].iloc[0]
        i = m[(m.run == "CE 160k") & (m.target == tgt)].index[0]
        for a, b in [("dice", "dice_mean"), ("iou", "iou_mean"), ("precision", "precision_mean"),
                     ("recall", "recall_mean"), ("hd95_mean", "hd95_mean"), ("hd95_median", "hd95_median"),
                     ("n_empty_pred", "miss_n"), ("precision_pooled", "precision_pooled"),
                     ("recall_pooled", "recall_pooled")]:
            m.loc[i, a] = q[b]

    # CE (mốc) = trung bình CE#1, CE#2; nhiễu = nửa khoảng cách giữa hai lần chạy
    num = [c for c in m.columns if c not in ("run", "target")]
    ce = (m[m.run.isin(["CE#1", "CE#2"])].groupby("target")[num].mean().reset_index().assign(run="CE"))
    m = pd.concat([m, ce], ignore_index=True)

    size = []
    for key, label, _ in RUNS:
        s = P[label]["size"].copy()
        if P[label]["size_hd"] is not None:
            s = s.merge(P[label]["size_hd"][["target", "size_bin", "hd95_median"]], on=["target", "size_bin"], how="left")
        size.append(s.assign(run=label))
    size = pd.concat(size, ignore_index=True)
    snum = [c for c in size.columns if c not in ("run", "target", "size_bin")]
    ce_s = (size[size.run.isin(["CE#1", "CE#2"])].groupby(["target", "size_bin"])[snum].mean()
            .reset_index().assign(run="CE"))
    size = pd.concat([size, ce_s], ignore_index=True)

    curves = []
    for key, label, _ in RUNS:
        for v in P[label]["val"]:
            curves.append({"run": label, "kind": "val", **v})
        for it, lr, loss in P[label]["train"]:
            curves.append({"run": label, "kind": "train", "iter": it, "lr": lr, "loss": loss})
    return m, size, pd.DataFrame(curves)


def domain_gap(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run in m.run.unique():
        k = m[(m.run == run) & (m.target == "kvasir_seg/test")].iloc[0]
        c = m[(m.run == run) & (m.target == "cvc_clinicdb/all")].iloc[0]
        rows.append({"run": run, **{f"d_{x}": c[x] - k[x] for x in
                                    ["dice", "iou", "precision", "recall", "hd95_mean", "hd95_median"]},
                     "dice_retained_pct": 100 * c.dice / k.dice})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- biểu đồ
def _tag(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=TXT2, va="bottom")


def fig_delta(m: pd.DataFrame, out: Path):
    """Hiệu so với CE (điểm %), mỗi metric một hàng, hai miền hai cột; dải xám = nhiễu CE#1 vs CE#2."""
    mets = [("dice", "Dice"), ("iou", "IoU"), ("precision", "Precision"), ("recall", "Recall")]
    runs = LOSSES + ["CE 160k"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, tgt in zip(axes, TARGETS):
        base = m[(m.run == "CE") & (m.target == tgt)].iloc[0]
        c1 = m[(m.run == "CE#1") & (m.target == tgt)].iloc[0]
        c2 = m[(m.run == "CE#2") & (m.target == tgt)].iloc[0]
        for i, (k, name) in enumerate(mets):
            y = len(mets) - 1 - i
            noise = abs(c1[k] - c2[k]) * 100 / 2
            ax.add_patch(plt.Rectangle((-noise, y - 0.38), 2 * noise, 0.76, color="#d9d9d9", lw=0, zorder=1))
            for j, r in enumerate(runs):
                v = (m[(m.run == r) & (m.target == tgt)].iloc[0][k] - base[k]) * 100
                yy = y + 0.27 - j * 0.18
                ax.plot([0, v], [yy, yy], color=COL[r], lw=2, zorder=2, solid_capstyle="round")
                ax.plot(v, yy, MARK[r], ms=8, color=COL[r], mec=COL[r] if r == "CE 160k" else "white", mew=1.5, zorder=3,
                        mfc=COL[r] if r != "CE 160k" else "white")
                ax.text(v + (0.12 if v >= 0 else -0.12), yy, f"{v:+.1f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=8, color=TXT)
        ax.axvline(0, color=TXT2, lw=1)
        ax.set_yticks(range(len(mets)), [n for _, n in mets][::-1])
        ax.set_xlim(-4.2, 4.2)
        ax.set_xlabel("hiệu so với CE 16k (điểm %, trung bình theo ảnh)")
        ax.set_title(TARGETS[tgt])
        ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker=MARK[r], color=COL[r], lw=2, ms=8, mec=COL[r] if r == "CE 160k" else "white",
                      mfc=COL[r] if r != "CE 160k" else "white", label=r) for r in runs]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", label="nhiễu: ±½|CE#1 − CE#2|"))
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Đổi loss dịch Precision/Recall, gần như không đổi Dice/IoU", y=1.10, fontweight="bold")
    fig.savefig(out)
    plt.close(fig)


def fig_pr(m: pd.DataFrame, out: Path):
    """Điểm làm việc P–R: chấm tròn = Kvasir, mũi tên tới hình vuông = CVC. Nền: đường đồng mức F1 = 2PR/(P+R)."""
    fig, ax = plt.subplots(figsize=(7.2, 6))
    rr, pp = np.meshgrid(np.linspace(0.85, 1.0, 300), np.linspace(0.85, 1.0, 300))
    f1 = 2 * rr * pp / (rr + pp)
    cs = ax.contour(rr, pp, f1, levels=[0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94], colors="#cfcfcf", linewidths=0.8)
    for lv, seg in zip(cs.levels, cs.allsegs):  # nhãn F1 (= Dice nếu P, R cộng dồn) ở mép trên khung
        pts = np.vstack(seg) if seg else np.empty((0, 2))
        pts = pts[(pts[:, 1] < 0.938) & (pts[:, 0] > 0.876) & (pts[:, 0] < 0.968)]
        if len(pts):
            x0, y0 = pts[np.argmax(pts[:, 1])]
            ax.text(x0, y0, f"F1 {lv:.2f}", fontsize=7, color="#9c9c9c", ha="center", va="bottom")
    for r in ["CE#1", "CE#2", "CE 160k"] + LOSSES:
        k = m[(m.run == r) & (m.target == "kvasir_seg/test")].iloc[0]
        c = m[(m.run == r) & (m.target == "cvc_clinicdb/all")].iloc[0]
        col = COL[r]
        ax.annotate("", xy=(c.recall, c.precision), xytext=(k.recall, k.precision),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=6, shrinkB=6, alpha=0.85))
        ec = col if r == "CE 160k" else "white"
        ax.plot(k.recall, k.precision, "o", ms=10, color=col, mec=ec, mew=2,
                mfc=col if r != "CE 160k" else "white")
        ax.plot(c.recall, c.precision, "s", ms=9, color=col, mec=ec, mew=2,
                mfc=col if r != "CE 160k" else "white")
        if r != "CE#2":
            lab = "CE (×2)" if r == "CE#1" else r
            dx, dy = {"Tversky": (0.002, -0.006), "CE 160k": (-0.0125, 0.003)}.get(r, (0.002, 0.003))
            ax.text(k.recall + dx, k.precision + dy, lab, fontsize=9, color=TXT)
    ax.set_xlim(0.875, 0.97)
    ax.set_ylim(0.87, 0.94)
    ax.set_aspect("equal")
    ax.set_xlabel("Recall (trung bình theo ảnh)  → bắt được nhiều polyp hơn")
    ax.set_ylabel("Precision (trung bình theo ảnh)  → ít vẽ thừa hơn")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=TXT2, ms=9, label="Kvasir test (trong miền)"),
                       Line2D([], [], marker="s", ls="", color=TXT2, ms=8, label="CVC all (chuyển miền)")],
              loc="upper left")
    ax.set_title("Loss chọn điểm làm việc P–R; chuyển miền kéo mọi loss\ntheo cùng một hướng (mũi tên song song)")
    fig.savefig(out)
    plt.close(fig)


def fig_hd95(m: pd.DataFrame, out: Path):
    runs = ["CE#1", "CE#2"] + LOSSES + ["CE 160k"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (k, name) in zip(axes, [("hd95_median", "HD95 trung vị (ca điển hình: độ chính xác biên)"),
                                    ("hd95_mean", "HD95 trung bình (bị ca hỏng nặng kéo lên)")]):
        x = np.arange(len(TARGETS))
        wdt = 0.8 / len(runs)
        for j, r in enumerate(runs):
            vals = [m[(m.run == r) & (m.target == t)].iloc[0][k] for t in TARGETS]
            b = ax.bar(x - 0.4 + wdt * (j + 0.5), vals, wdt - 0.02, color=COL[r], edgecolor="white", lw=0,
                       hatch="///" if r in ("CE#2", "CE 160k") else None, label=r)
            for xi, v in zip(x - 0.4 + wdt * (j + 0.5), vals):
                ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=TXT)
        ax.set_xticks(x, [TARGETS[t] for t in TARGETS])
        ax.set_ylabel("pixel (ảnh 256 × 256)")
        ax.set_title(name, fontsize=10)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=9)
    fig.suptitle("HD95: Tversky làm biên ca điển hình xấu đi ~1 px, đổi lại ít ca hỏng nặng hơn ở CVC",
                 fontweight="bold", y=1.02)
    fig.savefig(out)
    plt.close(fig)


def fig_gap(gap: pd.DataFrame, m: pd.DataFrame, out: Path):
    runs = ["CE#1", "CE#2"] + LOSSES + ["CE 160k"]
    mets = [("d_dice", "ΔDice"), ("d_iou", "ΔIoU"), ("d_precision", "ΔPrecision"), ("d_recall", "ΔRecall")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [3, 1.2]})
    x = np.arange(len(mets))
    wdt = 0.8 / len(runs)
    for j, r in enumerate(runs):
        g = gap[gap.run == r].iloc[0]
        vals = [g[k] * 100 for k, _ in mets]
        xs = x - 0.4 + wdt * (j + 0.5)
        ax.bar(xs, vals, wdt - 0.02, color=COL[r], hatch="///" if r in ("CE#2", "CE 160k") else None,
               edgecolor="white", lw=0, label=r)
        for xi, v in zip(xs, vals):
            ax.text(xi, v - 0.12, f"{v:.1f}", ha="center", va="top", fontsize=7.5, color=TXT)
    ax.axhline(0, color=TXT2, lw=1)
    ax.set_xticks(x, [n for _, n in mets])
    ax.set_ylabel("CVC − Kvasir (điểm %)")
    ax.set_ylim(-8, 0.8)
    ax.set_title("Mức sụt khi chuyển miền gần như giống nhau ở mọi loss")
    ax.legend(ncol=6, loc="lower center", fontsize=8.5, bbox_to_anchor=(0.5, -0.32))
    ax.grid(axis="x", visible=False)
    vals = [gap[gap.run == r].iloc[0].dice_retained_pct for r in runs]
    # chấm (không dùng cột: trục không bắt đầu từ 0)
    for i, (r, v) in enumerate(zip(runs, vals)):
        y = len(runs) - 1 - i
        ax2.plot(v, y, MARK[r], ms=10, color=COL[r], mec=COL[r] if r == "CE 160k" else "white", mew=1.5,
                 mfc="white" if r == "CE 160k" else COL[r])
        ax2.text(v + 0.12, y, f"{v:.1f}%", va="center", fontsize=8.5, color=TXT)
    ax2.set_yticks(range(len(runs))[::-1], runs)
    ax2.set_xlim(93, 97)
    ax2.set_title("% Dice giữ lại (CVC / Kvasir)")
    ax2.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def fig_size_delta(size: pd.DataFrame, out: Path):
    """Heatmap hiệu so với CE theo nhóm diện tích: Dice, Recall, Precision (điểm %), HD95 trung vị (px)."""
    mets = [("dice_mean", "Dice", 100), ("recall_mean", "Recall", 100), ("precision_mean", "Precision", 100),
            ("hd95_median", "HD95 tv (px)", 1)]
    NOISE = "CE#2 − CE#1"
    runs = [NOISE] + LOSSES + ["CE 160k"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"wspace": 0.04})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#c0392b", "#f2a7a0", "#efefef",
                                                                       "#9dc8f7", "#1b64be"])
    for ax, tgt in zip(axes, TARGETS):
        M = np.zeros((len(runs), len(mets) * 3))
        for i, r in enumerate(runs):
            for jm, (k, _, sc) in enumerate(mets):
                for jb, b in enumerate(BINS):
                    a, ref = ("CE#2", "CE#1") if r == NOISE else (r, "CE")
                    v = size[(size.run == a) & (size.target == tgt) & (size.size_bin == b)][k].iloc[0]
                    v0 = size[(size.run == ref) & (size.target == tgt) & (size.size_bin == b)][k].iloc[0]
                    M[i, jm * 3 + jb] = (v - v0) * sc
        # màu: xanh = tốt hơn CE, đỏ = xấu hơn (HD95 đảo dấu vì nhỏ hơn là tốt); |giá trị| ≥ 4 bão hòa
        good = M.copy()
        good[:, 9:] *= -1
        ax.imshow(np.clip(good, -4, 4), cmap=cmap, vmin=-4, vmax=4, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(good[i, j]) > 3 else TXT)
        ax.set_xticks(range(12), BINS * 4, fontsize=8)
        ax.set_yticks(range(len(runs)), runs if tgt == "kvasir_seg/test" else [""] * len(runs))
        for jm, (_, name, _) in enumerate(mets):
            ax.text(jm * 3 + 1, -0.85, name, ha="center", fontsize=9, fontweight="bold", color=TXT)
            if jm:
                ax.axvline(jm * 3 - 0.5, color="white", lw=3)
        ax.grid(False)
        ax.axhline(0.5, color="white", lw=4)
        ax.set_title(TARGETS[tgt], pad=30)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Hiệu so với CE 16k theo nhóm diện tích polyp (xanh: tốt hơn CE, đỏ: xấu hơn)\n"
                 "hàng đầu = nhiễu giữa hai lần chạy CE giống hệt cấu hình; Dice/Recall/Precision: điểm %, HD95: px",
                 fontweight="bold", y=1.12, fontsize=10.5)
    fig.savefig(out)
    plt.close(fig)


def fig_size_pr(size: pd.DataFrame, out: Path):
    runs = ["CE"] + LOSSES
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True)
    for row, tgt in enumerate(TARGETS):
        for col, (k, name) in enumerate([("recall_mean", "Recall"), ("precision_mean", "Precision"),
                                         ("area_ratio_median", "Dự đoán / thật (trung vị)")]):
            ax = axes[row, col]
            for r in runs:
                s = size[(size.run == r) & (size.target == tgt)].set_index("size_bin").loc[BINS]
                ax.plot(range(3), s[k], marker=MARK[r], color=COL[r], lw=2, ms=8, mec="white", mew=1.5, label=r)
            if k == "area_ratio_median":
                ax.axhline(1, color=TXT2, lw=1, ls="--")
            ax.set_xticks(range(3), ["nhỏ <5%", "vừa 5–15%", "lớn ≥15%"])
            ax.set_title(f"{name} — {TARGETS[tgt].split(' (')[0]}", fontsize=10)
    axes[0, 0].legend(fontsize=8.5)
    fig.suptitle("Tversky tăng recall ở mọi nhóm, nhưng chỉ có lợi ròng ở polyp lớn CVC; polyp nhỏ bị vẽ to thêm",
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_errors(size: pd.DataFrame, out: Path):
    runs = ["CE#1", "CE#2"] + LOSSES
    cols = [("under_seg_pct", "% ảnh vẽ thiếu > 20% diện tích"), ("over_seg_pct", "% ảnh vẽ thừa > 25% diện tích"),
            ("fail_pct", "% ảnh hỏng (Dice < 0.5)")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharey="col")
    for row, tgt in enumerate(TARGETS):
        for col, (k, name) in enumerate(cols):
            ax = axes[row, col]
            wdt = 0.8 / len(runs)
            for j, r in enumerate(runs):
                s = size[(size.run == r) & (size.target == tgt)].set_index("size_bin").loc[BINS]
                xs = np.arange(3) - 0.4 + wdt * (j + 0.5)
                ax.bar(xs, s[k], wdt - 0.02, color=COL[r], hatch="///" if r == "CE#2" else None,
                       edgecolor="white", lw=0, label=r)
                if k != "fail_pct":
                    for xi, v in zip(xs, s[k]):
                        if v >= 10:
                            ax.text(xi, v + 0.4, f"{v:.0f}", ha="center", fontsize=7, color=TXT)
            ax.set_xticks(range(3), ["nhỏ", "vừa", "lớn"])
            ax.set_title(f"{name}\n{TARGETS[tgt]}", fontsize=9.5)
            ax.grid(axis="x", visible=False)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("Cơ cấu lỗi theo nhóm diện tích: loss chuyển lỗi giữa 'thiếu' và 'thừa', không xóa được ca hỏng",
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_curves(curves: pd.DataFrame, P: dict, out: Path):
    runs = ["CE#1", "CE#2"] + LOSSES
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    v = curves[curves.kind == "val"]
    for r in runs:
        q = v[v.run == r]
        ls = "--" if r == "CE#2" else "-"
        axes[0].plot(q.iter / 1000, q.mIoU, marker=MARK[r], ls=ls, color=COL[r], lw=2, ms=6, mec="white", label=r)
        b = P[r]["best_iter"]
        axes[0].plot(b / 1000, q[q.iter == b].mIoU.iloc[0], marker="*", ms=14, color=COL[r], mec=TXT, mew=0.6)
        axes[1].plot(q.iter / 1000, (q.fg_Recall - q.fg_Precision) * 100, marker=MARK[r], ls=ls, color=COL[r],
                     lw=2, ms=6, mec="white")
    axes[0].set_xlabel("iter (nghìn)")
    axes[0].set_ylabel("mIoU val Kvasir (tiêu chí chọn checkpoint)")
    axes[0].set_title("Val mIoU; ★ = checkpoint được chọn")
    axes[0].legend(fontsize=8.5)
    axes[1].axhline(0, color=TXT2, lw=1)
    axes[1].set_xlabel("iter (nghìn)")
    axes[1].set_ylabel("Recall − Precision val (điểm %)")
    axes[1].set_title("Thiên lệch P/R trên val: > 0 = vẽ to")
    t = curves[curves.kind == "train"]
    for r in runs:
        q = t[t.run == r].copy()
        q["sm"] = q.loss.rolling(10, min_periods=1).mean()
        axes[2].plot(q.iter / 1000, q.sm / q.sm.iloc[19], color=COL[r], lw=1.6, ls="--" if r == "CE#2" else "-",
                     label=r)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("iter (nghìn)")
    axes[2].set_ylabel("train loss / train loss tại iter 1000 (log)")
    axes[2].set_title("Train loss (chuẩn hóa, trung bình trượt 500 iter)")
    fig.suptitle("Hội tụ: mọi loss hội tụ ổn; Focal và Tversky đạt val tốt nhất ở iter cuối",
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def gallery(P: dict, which: str, out: Path):
    """Ghép hàng 'dự đoán' của hình 5 ảnh kém nhất của mỗi lần chạy, mỗi lần chạy một hàng."""
    runs = ["CE#1", "Dice+BCE", "Focal", "Tversky", "CE 160k"]
    strips = []
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), 22)
    for r in runs:
        im = P[r]["images"].get(which)
        if im is None:
            continue
        top = im.crop((0, 90, im.width, 128))  # tên ảnh + Dice
        pred = im.crop((0, 683, im.width, im.height))  # hàng dự đoán + tỷ lệ dự đoán/thật
        lab_w = 150
        strip = Image.new("RGB", (im.width + lab_w, top.height + pred.height), "white")
        strip.paste(top, (lab_w, 0))
        strip.paste(pred, (lab_w, top.height))
        d = ImageDraw.Draw(strip)
        d.rectangle([0, 0, 8, strip.height], fill=COL[r])
        d.text((18, strip.height // 2 - 12), r, fill=TXT, font=font)
        strips.append(strip)
    head = P["CE#1"]["images"][which].crop((0, 0, P["CE#1"]["images"][which].width, 88))
    W = strips[0].width
    canvas = Image.new("RGB", (W, head.height + sum(s.height + 6 for s in strips)), "white")
    canvas.paste(head, (150, 0))
    y = head.height
    for s in strips:
        canvas.paste(s, (0, y))
        y += s.height + 6
    canvas.save(out, optimize=True)


def worst_table(P: dict) -> pd.DataFrame:
    rows = []
    for _, label, _ in RUNS:
        for tgt, lst in P[label]["worst"].items():
            for rank, (name, dice, area) in enumerate(lst, 1):
                rows.append({"run": label, "target": tgt, "rank": rank, "image": name, "dice": dice, "gt_area_pct": area})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fig-dir", default="report/figures/loss")
    ap.add_argument("--table-dir", default="report/tables")
    ap.add_argument("--ce160k-metrics", default="report/tables/segformer_metrics.csv")
    a = ap.parse_args()
    fig_dir, tab_dir = ROOT / a.fig_dir, ROOT / a.table_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    P = {}
    for key, label, nb in RUNS:
        P[label] = parse_notebook(ROOT / nb)
        r = P[label]
        print(f"{label:9s} train {len(r['train'])} dòng, val {len(r['val'])} điểm, best iter {r['best_iter']}, "
              f"test {list(r['test'])}, hình {list(r['images'])}")

    m, size, curves = build_tables(P, ROOT / a.ce160k_metrics)
    gap = domain_gap(m)
    worst = worst_table(P)
    m.to_csv(tab_dir / "loss_metrics.csv", index=False, float_format="%.4f")
    size.to_csv(tab_dir / "loss_by_size.csv", index=False, float_format="%.4f")
    gap.to_csv(tab_dir / "loss_domain_gap.csv", index=False, float_format="%.4f")
    curves.to_csv(tab_dir / "loss_curves.csv", index=False, float_format="%.6g")
    worst.to_csv(tab_dir / "loss_worst5.csv", index=False)

    fig_delta(m, fig_dir / "delta_vs_ce.png")
    fig_pr(m, fig_dir / "precision_recall.png")
    fig_hd95(m, fig_dir / "hd95.png")
    fig_gap(gap, m, fig_dir / "domain_gap.png")
    fig_size_delta(size, fig_dir / "by_size_delta.png")
    fig_size_pr(size, fig_dir / "by_size_pr.png")
    fig_errors(size, fig_dir / "error_modes.png")
    fig_curves(curves, P, fig_dir / "train_curves.png")
    gallery(P, "worst_cvc", fig_dir / "worst5_cvc_by_loss.png")
    gallery(P, "worst_kvasir", fig_dir / "worst5_kvasir_by_loss.png")

    show = m[m.run.isin(["CE", "CE#1", "CE#2"] + LOSSES + ["CE 160k"])]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(show[["run", "target", "dice", "iou", "precision", "recall", "hd95_mean", "hd95_median",
                    "n_empty_pred", "fail_pct", "dice_pooled"]].round(4).to_string(index=False))
        print(gap.round(4).to_string(index=False))
    print(f"bảng: {tab_dir}/loss_*.csv | hình: {fig_dir}")


if __name__ == "__main__":
    main()
