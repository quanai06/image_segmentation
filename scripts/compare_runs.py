"""So sánh các lần chạy (vd. các loss) trong miền và chuyển miền: bảng + biểu đồ cho báo cáo.

Mỗi lần chạy là một thư mục work-dir của train_segformer.py, cần `per_image.csv` (train_segformer.py
mới ghi ra) hoặc `analysis/per_image.csv` (ô 4b của notebook / scripts/analyze_errors.py); có
`log.jsonl` thì vẽ thêm đường cong huấn luyện.

    # SegFormer-B2 gốc (CE, 160k iter): trong miền vs chuyển miền
    python scripts/compare_runs.py --run CE=outputs/segformer_b2/kvasir_seg --out report/figures/segformer --prefix segformer

    # thí nghiệm loss: 4 lần chạy cùng lịch train, so với CE
    python scripts/compare_runs.py --ref CE \\
        --run CE=outputs/segformer_b2/kvasir_seg_ce --run Dice+BCE=outputs/segformer_b2/kvasir_seg_dice_bce \\
        --run Focal=outputs/segformer_b2/kvasir_seg_focal --run Tversky=outputs/segformer_b2/kvasir_seg_tversky \\
        --out report/figures/loss --prefix loss

Ghi ra <out>/*.png và <tables>/<prefix>_*.csv, <out>/summary.md (bảng markdown để dán vào báo cáo).

Quy ước:
- Metric theo TỪNG ẢNH rồi lấy trung bình (không bị polyp lớn chi phối); kèm số cộng dồn pixel.
- HD95 (pixel, ảnh 256): ảnh bỏ sót hẳn (dự đoán rỗng) tính bằng đường chéo ảnh 362 px.
- CI 95% bằng bootstrap. CVC-ClinicDB là khung hình liên tiếp của ~31 video nên các ảnh kề
  nhau không độc lập: dùng block bootstrap theo khối 20 khung liên tiếp (612 / 31 ≈ 20).
- So sánh với --ref: hiệu cặp theo từng ảnh (cùng ảnh, khác loss), CI bootstrap + Wilcoxon.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from medseg.paths import from_root, to_root  # noqa: E402

DIAG = math.hypot(256, 256)
SIZE_BINS = (0.05, 0.15)
SIZE_LABELS = ("nhỏ", "vừa", "lớn")
GOOD, FAIL = 0.8, 0.5
BLOCK = 20
# bảng màu phân loại đã kiểm tra mù màu (thứ tự cố định, không xoay vòng)
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e5e0"
ERR_COLORS = {"tốt": "#cfcfcf", "thiếu vùng": "#257de0", "thừa vùng": "#f47230", "bỏ sót": "#6a4ce2"}
PRETTY = {"kvasir_seg": "Kvasir-SEG", "cvc_clinicdb": "CVC-ClinicDB"}
METRICS = [("dice", "Dice"), ("iou", "IoU"), ("precision", "Precision"), ("recall", "Recall")]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="TÊN=THƯ_MỤC")
    p.add_argument("--ref", default=None, help="tên lần chạy làm mốc cho so sánh cặp")
    p.add_argument("--out", default="report/figures/compare")
    p.add_argument("--tables", default="report/tables")
    p.add_argument("--prefix", default="compare")
    return p.parse_args()


# ---------------------------------------------------------------- dữ liệu

def load_run(name: str, d: Path) -> pd.DataFrame:
    for f in (d / "per_image.csv", d / "analysis" / "per_image.csv"):
        if f.exists():
            df = pd.read_csv(f)
            if {"tp", "fp", "fn", "gt_frac", "hd95", "target"} <= set(df.columns):
                break
    else:
        raise FileNotFoundError(f"{d}: không có per_image.csv đủ cột (tp, fp, fn, gt_frac, hd95, target)")
    df = df.copy()
    df["run"] = name
    df["name"] = df["name"].astype(str)
    empty = (df.tp + df.fp == 0) & (df.tp + df.fn > 0)
    df["miss"] = empty
    df["hd95"] = np.where(empty, DIAG, df.hd95)
    df["area_ratio"] = (df.tp + df.fp) / (df.tp + df.fn)
    df["size_bin"] = pd.Categorical(np.select([df.gt_frac < SIZE_BINS[0], df.gt_frac < SIZE_BINS[1]],
                                              SIZE_LABELS[:2], SIZE_LABELS[2]), SIZE_LABELS, ordered=True)
    df["err"] = np.select([df.dice >= GOOD, df.tp == 0, df.fn >= df.fp], ["tốt", "bỏ sót", "thiếu vùng"], "thừa vùng")
    return df


def target_label(t: str, train_ds: str) -> str:
    ds, split = t.split("/")
    return f"{PRETTY.get(ds, ds)} {split} ({'trong miền' if ds == train_ds else 'chuyển miền'})"


def block_ids(names: pd.Series, target: str) -> np.ndarray:
    """Khối bootstrap: CVC theo khối BLOCK khung liên tiếp; tập khác mỗi ảnh một khối."""
    if target.startswith("cvc_clinicdb") and names.str.isdigit().all():
        return (names.astype(int).to_numpy() - 1) // BLOCK
    return np.arange(len(names))


def boot(values: np.ndarray, blocks: np.ndarray, stat=np.nanmean, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """CI 95% bootstrap theo khối (mỗi ảnh một khối = bootstrap thường)."""
    values = np.asarray(values, float)
    ub, inv = np.unique(blocks, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(ub))]
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        out[i] = stat(values[np.concatenate([groups[j] for j in pick])])
    return tuple(np.nanpercentile(out, [2.5, 97.5]))


# ---------------------------------------------------------------- bảng

def metric_table(df: pd.DataFrame, runs: list[str], targets: list[str]) -> pd.DataFrame:
    recs = []
    for r in runs:
        for t in targets:
            g = df[(df.run == r) & (df.target == t)].sort_values("name")
            if g.empty:
                continue
            b = block_ids(g.name, t)
            rec = {"run": r, "target": t, "n": len(g)}
            for col, _ in METRICS + [("hd95", "HD95")]:
                rec[f"{col}_mean"] = float(np.nanmean(g[col]))
                rec[f"{col}_lo"], rec[f"{col}_hi"] = boot(g[col].to_numpy(), b)
            rec["hd95_median"] = float(g.hd95.median())
            rec["hd95_p90"] = float(g.hd95.quantile(0.9))
            tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
            rec.update(dice_pooled=2 * tp / (2 * tp + fp + fn), precision_pooled=tp / (tp + fp), recall_pooled=tp / (tp + fn),
                       area_ratio_median=float(g.area_ratio.median()),
                       over_pct=100 * float((g.area_ratio > 1.25).mean()), under_pct=100 * float((g.area_ratio < 0.8).mean()),
                       fail_pct=100 * float((g.dice < FAIL).mean()), miss_n=int(g.miss.sum()))
            for e in ERR_COLORS:
                rec[f"err_{e}_pct"] = 100 * float((g.err == e).mean())
            recs.append(rec)
    return pd.DataFrame(recs)


def paired_table(df: pd.DataFrame, ref: str, runs: list[str], targets: list[str]) -> pd.DataFrame:
    from scipy.stats import wilcoxon
    recs = []
    for r in runs:
        if r == ref:
            continue
        for t in targets:
            a = df[(df.run == ref) & (df.target == t)].set_index("name")
            b = df[(df.run == r) & (df.target == t)].set_index("name")
            common = a.index.intersection(b.index).sort_values(key=lambda s: s.map(lambda x: int(x) if x.isdigit() else 0))
            if common.empty:
                continue
            blocks = block_ids(pd.Series(common), t)
            for col, lab in METRICS + [("hd95", "HD95")]:
                d = (b.loc[common, col] - a.loc[common, col]).to_numpy(float)
                ok = ~np.isnan(d)
                lo, hi = boot(d, blocks)
                try:
                    p = float(wilcoxon(d[ok]).pvalue) if ok.sum() > 10 and np.any(d[ok] != 0) else float("nan")
                except ValueError:
                    p = float("nan")
                recs.append({"run": r, "ref": ref, "target": t, "metric": lab, "n": int(ok.sum()),
                             "diff_mean": float(np.nanmean(d)), "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p,
                             "better_pct": 100 * float(np.mean(d[ok] < 0 if col == "hd95" else d[ok] > 0))})
    return pd.DataFrame(recs)


def size_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["run", "target", "size_bin"], observed=True)
    return g.agg(n=("dice", "size"), dice=("dice", "mean"), precision=("precision", "mean"),
                 recall=("recall", "mean"), hd95_median=("hd95", "median"),
                 fail_pct=("dice", lambda x: 100 * (x < FAIL).mean())).reset_index()


# ---------------------------------------------------------------- hình

def style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelcolor": INK2,
        "axes.edgecolor": "#b5b4ae", "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 100,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def save(fig, out: Path, name: str) -> Path:
    path = out / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def series_of(runs, targets, labels):
    """Một lần chạy: tô theo tập (trong miền / chuyển miền). Nhiều lần chạy: tô theo lần chạy, mỗi tập một ô."""
    if len(runs) == 1:
        return [(runs[0], targets, [(t, labels[t], SERIES[i]) for i, t in enumerate(targets)])]
    return [(None, [t], [(r, r, SERIES[i]) for i, r in enumerate(runs)]) for t in targets]


def plot_metrics_bar(tab, runs, targets, labels, out):
    single = len(runs) == 1
    panels = [targets] if single else [[t] for t in targets]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 4.2), squeeze=False)
    for ax, ts in zip(axes[0], panels):
        series = [(runs[0], t, labels[t]) for t in ts] if single else [(r, ts[0], r) for r in runs]
        w = 0.8 / len(series)
        for i, (r, t, lab) in enumerate(series):
            row = tab[(tab.run == r) & (tab.target == t)].iloc[0]
            x = np.arange(len(METRICS)) + (i - (len(series) - 1) / 2) * w
            m = np.array([row[f"{c}_mean"] for c, _ in METRICS])
            lo = np.array([row[f"{c}_lo"] for c, _ in METRICS])
            hi = np.array([row[f"{c}_hi"] for c, _ in METRICS])
            ax.bar(x, m, w - 0.03, color=SERIES[i], label=lab, edgecolor="white", linewidth=1)
            ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
            for xx, v, h in zip(x, m, hi):
                ax.annotate(f"{v:.3f}", (xx, h), textcoords="offset points", xytext=(0, 2), ha="center",
                            fontsize=7 if len(series) > 2 else 8, color=INK2, rotation=90 if len(series) > 2 else 0,
                            va="bottom")
        ax.set_xticks(range(len(METRICS)), [lab for _, lab in METRICS])
        ax.set_ylim(0.5, 1.06 if len(series) <= 2 else 1.12)
        ax.set_ylabel("trung bình theo ảnh (CI 95%)")
        ax.grid(axis="x", visible=False)
        ax.set_title("Trong miền vs chuyển miền" if single else labels[ts[0]])
        if single:
            ax.legend(loc="lower left", fontsize=9)
    if not single:
        fig.legend(handles=[Patch(color=SERIES[i], label=r) for i, r in enumerate(runs)], loc="upper center",
                   ncol=len(runs), bbox_to_anchor=(0.5, 1.06), fontsize=10)
    fig.tight_layout()
    return save(fig, out, "metrics_bar.png")


def plot_pr(tab, runs, targets, labels, train_ds, out):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    marks = {t: ("o" if t.startswith(train_ds) else "s") for t in targets}
    for i, r in enumerate(runs):
        pts = []
        for t in targets:
            row = tab[(tab.run == r) & (tab.target == t)]
            if row.empty:
                continue
            row = row.iloc[0]
            x, y = row.recall_mean, row.precision_mean
            ax.errorbar(x, y, xerr=[[x - row.recall_lo], [row.recall_hi - x]], yerr=[[y - row.precision_lo], [row.precision_hi - y]],
                        fmt=marks[t], color=SERIES[i], ms=9, mec="white", mew=1.5, elinewidth=1.2, capsize=0, zorder=3)
            pts.append((x, y))
        if len(pts) == 2:
            ax.annotate("", pts[1], pts[0], arrowprops=dict(arrowstyle="->", color=SERIES[i], lw=1.3, alpha=0.7))
        if len(runs) == 1:
            ax.annotate(r, pts[0], textcoords="offset points", xytext=(8, 4), fontsize=9, color=INK)
    lo = min(tab.recall_lo.min(), tab.precision_lo.min()) - 0.02
    ax.plot([lo, 1], [lo, 1], ls="--", color=INK2, lw=1)
    ax.text(lo + 0.005, 1 - 0.01, "precision > recall\n(thiên về thiếu vùng)", fontsize=8, color=INK2, va="top")
    ax.text(1 - 0.005, lo + 0.005, "recall > precision\n(thiên về lấn ra)", fontsize=8, color=INK2, ha="right")
    ax.set(xlim=(lo, 1), ylim=(lo, 1), xlabel="Recall (trung bình theo ảnh)", ylabel="Precision (trung bình theo ảnh)",
           title="Đánh đổi Precision–Recall; mũi tên: trong miền → chuyển miền")
    handles = [Line2D([], [], marker=marks[t], ls="", color=INK2, ms=8, label=labels[t]) for t in targets]
    if len(runs) > 1:
        handles += [Patch(color=SERIES[i], label=r) for i, r in enumerate(runs)]
    ax.legend(handles=handles, loc="lower left", fontsize=8.5)
    ax.set_aspect("equal")
    fig.tight_layout()
    return save(fig, out, "precision_recall.png")


def _group_box(ax, data, positions, color, w):
    ax.boxplot(data, positions=positions, widths=w, showfliers=False,
               boxprops=dict(color=color, lw=1.3), medianprops=dict(color=color, lw=2.2),
               whiskerprops=dict(color=color), capprops=dict(color=color))


def plot_hd95(df, runs, targets, labels, out):
    fig, ax = plt.subplots(figsize=(max(6.5, 2.2 * len(targets) * max(1, len(runs) / 2)), 4.3))
    single = len(runs) == 1
    series = [(runs[0], t, labels[t]) for t in targets] if single else [(r, None, r) for r in runs]
    w = 0.5 if single else 0.8 / len(series)
    rng = np.random.default_rng(0)
    for i, (r, t_fix, lab) in enumerate(series):
        for j, t in enumerate(targets):
            if t_fix and t != t_fix:
                continue
            v = df[(df.run == r) & (df.target == t)].hd95.dropna().to_numpy()
            x = i if single else j + (i - (len(series) - 1) / 2) * w
            _group_box(ax, [v], [x], SERIES[i], w * 0.7)
            ax.scatter(x + rng.uniform(-w * 0.25, w * 0.25, len(v)), v, s=6, color=SERIES[i], alpha=0.3, lw=0, zorder=2)
            ax.scatter([x], [v.mean()], marker="D", s=28, color=INK, zorder=4)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200, 362], ["1", "2", "5", "10", "20", "50", "100", "200", "362\n(bỏ sót)"])
    if single:
        ax.set_xticks(range(len(targets)), [labels[t] for t in targets])
    else:
        ax.set_xticks(range(len(targets)), [labels[t] for t in targets])
        ax.legend(handles=[Patch(color=SERIES[i], label=r) for i, r in enumerate(runs)], loc="upper left", ncol=len(runs), fontsize=9)
    ax.set(ylabel="HD95 (pixel, ảnh 256, log)", title="HD95 từng ảnh (◆ trung bình; hộp: trung vị, tứ phân vị)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, out, "hd95_box.png")


def plot_ecdf(df, runs, targets, labels, out):
    single = len(runs) == 1
    panels = [targets] if single else [[t] for t in targets]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4), squeeze=False)
    for ax, ts in zip(axes[0], panels):
        series = [(runs[0], t, labels[t]) for t in ts] if single else [(r, ts[0], r) for r in runs]
        for i, (r, t, lab) in enumerate(series):
            v = np.sort(df[(df.run == r) & (df.target == t)].dice.to_numpy())
            ax.step(v, np.arange(1, len(v) + 1) / len(v) * 100, where="post", color=SERIES[i], lw=2, label=lab)
        ax.axvline(FAIL, color=INK2, ls=":", lw=1)
        ax.axvline(GOOD, color=INK2, ls=":", lw=1)
        ax.text(FAIL, 97, " hỏng", fontsize=8, color=INK2, va="top")
        ax.text(GOOD, 97, " tốt", fontsize=8, color=INK2, va="top")
        ax.set(xlabel="Dice từng ảnh", ylabel="% ảnh có Dice ≤ x", xlim=(-0.02, 1.0), ylim=(0, 100),
               title="Phân bố Dice (đường càng thấp/phải càng tốt)" if single else labels[ts[0]])
        ax.legend(loc="upper left", fontsize=9, bbox_to_anchor=(0, 0.9))
    fig.tight_layout()
    return save(fig, out, "dice_ecdf.png")


def plot_size(df, runs, targets, labels, out):
    cols = [("dice", "Dice"), ("recall", "Recall"), ("precision", "Precision")]
    single = len(runs) == 1
    rows = [targets] if single else [[t] for t in targets]
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 3.6 * len(rows)), squeeze=False)
    for ri, ts in enumerate(rows):
        series = [(runs[0], t, labels[t]) for t in ts] if single else [(r, ts[0], r) for r in runs]
        for ci, (col, lab) in enumerate(cols):
            ax = axes[ri, ci]
            for i, (r, t, sl) in enumerate(series):
                g = df[(df.run == r) & (df.target == t)]
                m = g.groupby("size_bin", observed=False)[col].mean().reindex(SIZE_LABELS)
                ax.plot(range(3), m.to_numpy(), "o-", color=SERIES[i], lw=2, ms=7, label=sl, mec="white", mew=1.2)
            ax.set_xticks(range(3), [f"{b}\n{e}" for b, e in zip(SIZE_LABELS, ("<5%", "5–15%", "≥15%"))])
            ax.set_xlim(-0.3, 2.3)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{lab}" + ("" if single else f" — {labels[ts[0]]}"), fontsize=10)
            if ci == 0 and ri == 0 and single:
                ax.legend(fontsize=8.5, loc="lower left")
    for ax in axes.ravel():
        lo = ax.get_ylim()[0]
        ax.set_ylim(max(0.4, lo), 1.0)
    fig.suptitle("Theo diện tích polyp (tỷ lệ polyp / ảnh)", fontweight="bold", y=1.04 if not single else 1.01)
    if not single:
        fig.legend(handles=[Patch(color=SERIES[i], label=r) for i, r in enumerate(runs)], loc="upper center",
                   ncol=len(runs), bbox_to_anchor=(0.5, 1.0), fontsize=10)
    fig.tight_layout()
    return save(fig, out, "by_size.png")


def plot_error_types(tab, runs, targets, labels, out):
    rows = [(r, t) for t in targets for r in runs if not tab[(tab.run == r) & (tab.target == t)].empty]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    for yy, (r, t) in zip(y, rows):
        row = tab[(tab.run == r) & (tab.target == t)].iloc[0]
        left = 0.0
        for e, c in ERR_COLORS.items():
            v = row[f"err_{e}_pct"]
            ax.barh(yy, v, left=left, color=c, edgecolor="white", linewidth=2, height=0.7)
            if v >= 4:
                ax.text(left + v / 2, yy, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                        color=INK if e == "tốt" else "white")
            left += v
    lab = [labels[t] if len(runs) == 1 else f"{r} · {labels[t].split(' (')[1].rstrip(')')}" for r, t in rows]
    ax.set_yticks(y, lab)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% ảnh")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=c, label=e) for e, c in ERR_COLORS.items()], loc="upper center",
              bbox_to_anchor=(0.5, -0.32 if len(rows) <= 2 else -0.12), ncol=4, fontsize=9)
    ax.set_title(f"Kiểu lỗi từng ảnh (tốt: Dice ≥ {GOOD}; còn lại xếp theo FN/FP)")
    fig.tight_layout()
    return save(fig, out, "error_types.png")


def plot_domain_gap(tab, runs, targets, train_ds, out):
    ins = [t for t in targets if t.startswith(train_ds)]
    outs = [t for t in targets if not t.startswith(train_ds)]
    if not ins or not outs:
        return None
    t_in, t_out = ins[0], outs[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 1.6]})
    w = 0.8 / len(runs)
    for i, r in enumerate(runs):
        a = tab[(tab.run == r) & (tab.target == t_in)].iloc[0]
        b = tab[(tab.run == r) & (tab.target == t_out)].iloc[0]
        d = [100 * (b[f"{c}_mean"] - a[f"{c}_mean"]) for c, _ in METRICS]
        x = np.arange(len(METRICS)) + (i - (len(runs) - 1) / 2) * w
        a1.bar(x, d, w - 0.03, color=SERIES[i], label=r)
        for xx, v in zip(x, d):
            a1.annotate(f"{v:+.1f}", (xx, v), textcoords="offset points", xytext=(0, -10 if v < 0 else 2),
                        ha="center", fontsize=7.5, color=INK2)
        for k, (col, hatch) in enumerate((("hd95_median", None), ("hd95_mean", "///"))):
            hd = b[col] - a[col]
            xx = k + (i - (len(runs) - 1) / 2) * w
            a2.bar(xx, hd, w - 0.03, color=SERIES[i], hatch=hatch, edgecolor="white", linewidth=0)
            a2.annotate(f"{hd:+.1f}", (xx, hd), textcoords="offset points", xytext=(0, 2 if hd >= 0 else -10),
                        ha="center", fontsize=7.5, color=INK2)
    a1.axhline(0, color=INK, lw=1)
    a1.set_xticks(range(len(METRICS)), [lab for _, lab in METRICS])
    a1.set(ylabel="chuyển miền − trong miền (điểm %)", title="Mức sụt khi chuyển miền")
    a1.grid(axis="x", visible=False)
    if len(runs) > 1:
        fig.legend(handles=[Patch(color=SERIES[i], label=r) for i, r in enumerate(runs)], loc="upper center",
                   ncol=len(runs), bbox_to_anchor=(0.5, 1.07), fontsize=10)
    a2.axhline(0, color=INK, lw=1)
    a2.set_xticks([0, 1], ["trung vị", "trung bình"])
    a2.set(ylabel="Δ HD95 (px, dương = tệ hơn)", title="Δ HD95")
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, out, "domain_gap.png")


def plot_curves(run_dirs, runs, out):
    logs = {}
    for r in runs:
        f = run_dirs[r] / "log.jsonl"
        if f.exists():
            recs = [json.loads(line) for line in open(f, encoding="utf-8")]
            logs[r] = recs
    if not logs:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
    for i, r in enumerate(runs):
        if r not in logs:
            continue
        tr = [x for x in logs[r] if "loss" in x]
        va = [x for x in logs[r] if x.get("split") == "val"]
        if tr:
            it = np.array([x["iter"] for x in tr])
            lo = np.array([x["loss"] for x in tr])
            k = max(1, len(lo) // 100)
            sm = np.convolve(lo, np.ones(k) / k, mode="valid")
            a1.plot(it[k - 1:], sm / sm[0], color=SERIES[i], lw=1.8, label=r)
        if va:
            a2.plot([x["iter"] for x in va], [x["fg_Dice"] for x in va], "o-", color=SERIES[i], lw=2, ms=5, label=r, mec="white")
            b = max(va, key=lambda x: x["mIoU"])
            a2.scatter([b["iter"]], [b["fg_Dice"]], s=120, facecolor="none", edgecolor=SERIES[i], lw=1.5, zorder=4)
    a1.set_yscale("log")
    a1.set(xlabel="iter", ylabel="loss / loss lúc đầu (log)", title="Train loss (chuẩn hóa vì mỗi loss một thang)")
    a2.set(xlabel="iter", ylabel="Dice lớp polyp (cộng dồn)", title="Val Kvasir-SEG (○: checkpoint được chọn, theo mIoU)")
    for a in (a1, a2):
        a.legend(fontsize=9)
    fig.tight_layout()
    return save(fig, out, "train_curves.png")


# ---------------------------------------------------------------- markdown

def fmt_ci(row, col, nd=3):
    return f"{row[f'{col}_mean']:.{nd}f} [{row[f'{col}_lo']:.{nd}f}, {row[f'{col}_hi']:.{nd}f}]"


def summary_md(tab, ptab, stab, runs, targets, labels, train_ds) -> str:
    L = ["## Bảng chính (trung bình theo ảnh, CI 95%)", "",
         "| Lần chạy | Tập | n | Dice | IoU | Precision | Recall | HD95 TB | HD95 trung vị | Dice cộng dồn | % hỏng | Bỏ sót hẳn |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in targets:
        for r in runs:
            q = tab[(tab.run == r) & (tab.target == t)]
            if q.empty:
                continue
            x = q.iloc[0]
            L.append(f"| {r} | {labels[t]} | {x.n} | {fmt_ci(x, 'dice')} | {fmt_ci(x, 'iou')} | {fmt_ci(x, 'precision')} "
                     f"| {fmt_ci(x, 'recall')} | {fmt_ci(x, 'hd95', 1)} | {x.hd95_median:.1f} | {x.dice_pooled:.3f} "
                     f"| {x.fail_pct:.1f}% | {x.miss_n} |")
    ins = [t for t in targets if t.startswith(train_ds)]
    outs = [t for t in targets if not t.startswith(train_ds)]
    if ins and outs:
        L += ["", "## Mức sụt khi chuyển miền (chuyển miền − trong miền)", "",
              "| Lần chạy | ΔDice | ΔIoU | ΔPrecision | ΔRecall | ΔHD95 trung vị (px) | Dice giữ lại |", "|---|---|---|---|---|---|---|"]
        for r in runs:
            a = tab[(tab.run == r) & (tab.target == ins[0])].iloc[0]
            b = tab[(tab.run == r) & (tab.target == outs[0])].iloc[0]
            L.append(f"| {r} | {b.dice_mean - a.dice_mean:+.3f} | {b.iou_mean - a.iou_mean:+.3f} | "
                     f"{b.precision_mean - a.precision_mean:+.3f} | {b.recall_mean - a.recall_mean:+.3f} | "
                     f"{b.hd95_median - a.hd95_median:+.1f} | {100 * b.dice_mean / a.dice_mean:.1f}% |")
    if ptab is not None and not ptab.empty:
        L += ["", f"## So sánh cặp với {ptab.ref.iloc[0]} (cùng ảnh; HD95 âm là tốt hơn)", "",
              "| Lần chạy | Tập | Metric | Hiệu TB [CI 95%] | Wilcoxon p | % ảnh tốt hơn |", "|---|---|---|---|---|---|"]
        for _, x in ptab.iterrows():
            sig = " *" if x.ci_lo > 0 or x.ci_hi < 0 else ""
            nd = 1 if x.metric == "HD95" else 3
            L.append(f"| {x.run} | {labels[x.target]} | {x.metric} | {x.diff_mean:+.{nd}f} [{x.ci_lo:+.{nd}f}, {x.ci_hi:+.{nd}f}]{sig} "
                     f"| {x.wilcoxon_p:.3g} | {x.better_pct:.0f}% |")
        L += ["", "\\* CI 95% không chứa 0."]
    L += ["", "## Theo diện tích polyp", "", "| Lần chạy | Tập | Nhóm | n | Dice | Precision | Recall | HD95 trung vị | % hỏng |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, x in stab.iterrows():
        L.append(f"| {x.run} | {labels[x.target]} | {x.size_bin} | {x.n} | {x.dice:.3f} | {x.precision:.3f} | {x.recall:.3f} "
                 f"| {x.hd95_median:.1f} | {x.fail_pct:.1f}% |")
    L += ["", "## Kiểu lỗi (% ảnh)", "", "| Lần chạy | Tập | " + " | ".join(ERR_COLORS) + " | Dự đoán/thật (trung vị) | % lấn > 1.25 | % thiếu < 0.8 |",
          "|---|---|" + "---|" * (len(ERR_COLORS) + 3)]
    for t in targets:
        for r in runs:
            q = tab[(tab.run == r) & (tab.target == t)]
            if q.empty:
                continue
            x = q.iloc[0]
            L.append(f"| {r} | {labels[t]} | " + " | ".join(f"{x[f'err_{e}_pct']:.1f}" for e in ERR_COLORS)
                     + f" | {x.area_ratio_median:.2f} | {x.over_pct:.1f} | {x.under_pct:.1f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    args = parse_args()
    run_dirs = {}
    for s in args.run:
        name, _, d = s.partition("=")
        run_dirs[name] = from_root(d)
    runs = list(run_dirs)
    df = pd.concat([load_run(r, d) for r, d in run_dirs.items()], ignore_index=True)
    targets = list(dict.fromkeys(df.target))
    train_ds = "kvasir_seg"
    for d in run_dirs.values():
        f = d / "config_used.json"
        if f.exists():
            train_ds = json.load(open(f, encoding="utf-8")).get("dataset", train_ds)
            break
    targets.sort(key=lambda t: not t.startswith(train_ds))
    labels = {t: target_label(t, train_ds) for t in targets}

    out, tables = from_root(args.out), from_root(args.tables)
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    style()

    tab = metric_table(df, runs, targets)
    ptab = paired_table(df, args.ref, runs, targets) if args.ref else None
    stab = size_table(df)
    stab["target"] = pd.Categorical(stab.target, targets, ordered=True)
    stab["run"] = pd.Categorical(stab.run, runs, ordered=True)
    stab = stab.sort_values(["target", "run", "size_bin"]).reset_index(drop=True)
    tab.to_csv(tables / f"{args.prefix}_metrics.csv", index=False)
    stab.to_csv(tables / f"{args.prefix}_by_size.csv", index=False)
    if ptab is not None:
        ptab.to_csv(tables / f"{args.prefix}_paired.csv", index=False)

    figs = [plot_metrics_bar(tab, runs, targets, labels, out), plot_pr(tab, runs, targets, labels, train_ds, out),
            plot_hd95(df, runs, targets, labels, out), plot_ecdf(df, runs, targets, labels, out),
            plot_size(df, runs, targets, labels, out), plot_error_types(tab, runs, targets, labels, out),
            plot_domain_gap(tab, runs, targets, train_ds, out), plot_curves(run_dirs, runs, out)]
    md = summary_md(tab, ptab, stab, runs, targets, labels, train_ds)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print("hình:", ", ".join(to_root(f) for f in figs if f))


if __name__ == "__main__":
    main()
