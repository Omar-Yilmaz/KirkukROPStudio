#!/usr/bin/env python3
"""Generate publication-ready thesis figures (Figs 1-3) for Well K-429 ROP Research."""

import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import openpyxl

OUT_DIR = pathlib.Path("artifacts/file_generation/ttl=63d/output")
XLSX_PATH = OUT_DIR / "K429_Drilling_Data.xlsx"
CSV_PATH = OUT_DIR / "k429_drilling_data.csv"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})

# Load clean ML data
df = pd.read_csv(CSV_PATH)
df["delta_m"] = df["depth_to_m"] - df["depth_from_m"]
df["mid_depth_m"] = 0.5 * (df["depth_from_m"] + df["depth_to_m"])
df["rop_mh"] = df["delta_m"] / df["drill_hr"]
df["bit_cum_hr"] = df.groupby("bit_no")["drill_hr"].cumsum() - 0.5 * df["drill_hr"]

# Load Daily Log (All Days) from workbook for Days-vs-Depth & Time Breakdown
wb = openpyxl.load_workbook(XLSX_PATH, data_only=True)
ws_log = wb["Daily Log (All Days)"]
log_rows = []
for r in range(5, ws_log.max_row + 1):
    day = ws_log.cell(r, 1).value
    depth = ws_log.cell(r, 4).value
    act = ws_log.cell(r, 5).value
    if day is not None:
        log_rows.append((int(day), depth, str(act or "")))
log_df = pd.DataFrame(log_rows, columns=["day", "depth_m", "activity"])

# =========================================================================
# FIGURE 1: Days vs. Depth Curve + 178-Day Well Time Breakdown
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1.0]})

valid_d = log_df.dropna(subset=["depth_m"])
ax1.plot(valid_d["day"], valid_d["depth_m"], color="#142F52", lw=2.2, label="Well K-429 Progress")
# Mark casing points
casings = [(22, 142.5, '20" Csg (142.5m)'), (65, 359.0, '13-3/8" Csg (359m)'),
           (114, 800.0, '9-5/8" Csg (800m)'), (154, 1158.0, '7" Csg (1,158m)'),
           (177, 1478.0, 'TD (1,478m)')]
for d_c, z_c, lbl in casings:
    ax1.scatter([d_c], [z_c], color="#D97706", s=38, zorder=5)
    ax1.annotate(lbl, xy=(d_c, z_c), xytext=(d_c - 32 if d_c > 130 else d_c + 5, z_c - 75 if d_c > 130 else z_c + 70),
                 fontsize=8.2, fontweight="bold", color="#142F52",
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8))

# Shade major flat-time zones (fishing / strike / waiting)
ax1.axvspan(83, 97, color="#FEF3C7", alpha=0.65, label="Fishing / Strike / Repair NPT")
ax1.axvspan(145, 159, color="#E2E8F0", alpha=0.65, label="Logging / Squeeze / 7\" Csg")
ax1.invert_yaxis()
ax1.set_xlabel("Rig Day (Day 14 to Day 191)")
ax1.set_ylabel("Measured Depth (m)")
ax1.set_title("A. Well K-429 Days vs. Depth Curve (2006)")
ax1.grid(True, alpha=0.3)
ax1.legend(frameon=False, fontsize=8.0, loc="lower left")

# Panel B: Activity Day Breakdown
counts = log_df["activity"].value_counts()
top_cats = counts.head(10).iloc[::-1]
colors = ["#B91C1C" if "Missing" in k else ("#142F52" if "Formation" in k else ("#D97706" if k in ("Waiting / Strike", "Rig Repair / NPT", "Fishing") else "#5B7FA6")) for k in top_cats.index]
bars = ax2.barh(top_cats.index, top_cats.values, color=colors, alpha=0.92)
for bar, val in zip(bars, top_cats.values):
    ax2.text(val + 0.8, bar.get_y() + bar.get_height()/2, f"{val}d ({val/len(log_df)*100:.1f}%)", va="center", fontsize=8.2)
ax2.set_xlim(0, top_cats.max() * 1.28)
ax2.set_xlabel("Number of Rig Days (out of 178 Logged Days)")
ax2.set_title("B. Well Time Breakdown (Drilling vs. NPT)")
ax2.grid(True, axis="x", alpha=0.3)

fig.suptitle("Figure 1: Well K-429 Drilling Progress & Time Distribution (Days 14–191)", fontsize=11.5, fontweight="bold", color="#142F52")
plt.savefig(OUT_DIR / "fig1_well_time_and_depth_curve.png", dpi=220, bbox_inches="tight")
plt.close()

# =========================================================================
# FIGURE 2: Correlation Matrix Heatmap + Hole-Section ROP Boxplot
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.9), constrained_layout=True, gridspec_kw={"width_ratios": [1.25, 1.0]})

corr_cols = ["mid_depth_m", "hole_size_in", "wob_ton", "rpm", "pp_psi", "q_lmin", "mw_gcc", "bit_cum_hr", "blind_drilling", "rop_mh"]
short_lbls = ["Depth", "Hole", "WOB", "RPM", "PP", "Flow Q", "MW", "Bit Hrs", "Blind", "ROP"]
C = df[corr_cols].corr().to_numpy()

im = ax1.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax1.set_xticks(range(len(short_lbls)))
ax1.set_yticks(range(len(short_lbls)))
ax1.set_xticklabels(short_lbls, rotation=40, ha="right", fontsize=8.5)
ax1.set_yticklabels(short_lbls, fontsize=8.5)
for i in range(len(short_lbls)):
    for j in range(len(short_lbls)):
        val = C[i, j]
        txt_col = "white" if abs(val) > 0.55 else "#0F172A"
        ax1.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=7.5)
cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
cbar.set_label("Pearson r", fontsize=8.5)
ax1.set_title("A. Drilling Parameter Correlation Matrix (K-429)")

# Panel B: Boxplot of ROP by Hole Section
holes = [26.0, 17.5, 12.25, 8.5, 6.0]
groups_rop = [df.loc[df["hole_size_in"] == h, "rop_mh"].to_numpy() for h in holes]
bp = ax2.boxplot(groups_rop, tick_labels=['26"', '17.5"', '12.25"\n(Loss Zone)', '8.5"\n(Shiranish)', '6"\n(Reservoir)'],
                 patch_artist=True, medianprops=dict(color="#D97706", lw=2.0))
for patch in bp["boxes"]:
    patch.set_facecolor("#DCE6F2")
    patch.set_edgecolor("#142F52")
ax2.set_ylabel("Interval ROP (m/h)")
ax2.set_xlabel("Hole Section Diameter")
ax2.set_title("B. ROP Distribution Across Hole Sections")
ax2.grid(True, axis="y", alpha=0.3)

fig.suptitle("Figure 2: Exploratory Data Analysis — Parameter Correlations & Section ROP Spread", fontsize=11.5, fontweight="bold", color="#142F52")
plt.savefig(OUT_DIR / "fig2_correlation_and_hole_boxplots.png", dpi=220, bbox_inches="tight")
plt.close()

# =========================================================================
# FIGURE 3: Bit-Run Performance (Drilled Meters vs. Avg ROP) + Residual Audit
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1.0]})

bit_grp = df.groupby("bit_no").agg(
    drilled_m=("delta_m", "sum"),
    hrs=("drill_hr", "sum"),
    hole=("hole_size_in", "first"),
).reset_index()
bit_grp["avg_rop"] = bit_grp["drilled_m"] / bit_grp["hrs"]

x = np.arange(len(bit_grp))
ax1.bar(x, bit_grp["drilled_m"], color="#DCE6F2", edgecolor="#142F52", lw=0.8, label="Drilled Footage (m)")
ax1.set_xticks(x)
ax1.set_xticklabels([f"B{int(b)}" for b in bit_grp["bit_no"]], rotation=45, fontsize=8)
ax1.set_ylabel("Footage Drilled per Bit (m)", color="#142F52")
ax1.set_xlabel("Bit Run Number (Well K-429)")
ax1.set_title("A. Bit Run Footage & Time-Weighted Average ROP")
ax1.grid(True, axis="y", alpha=0.25)

ax1_t = ax1.twinx()
ax1_t.plot(x, bit_grp["avg_rop"], "o-", color="#D97706", lw=1.8, ms=4.5, label="Avg ROP (m/h)")
ax1_t.set_ylabel("Average ROP (m/h)", color="#B45309")
ax1_t.set_ylim(0, 4.5)

# Panel B: Bit-Run ROP Decay Example (Dull Bit 22 vs Fresh Bit 23 + All 6" Bits)
d6 = df[df["hole_size_in"] == 6.0].copy()
for bno, col, mk in [(18, "#5B7FA6", "o"), (20, "#0F766E", "s"), (22, "#B91C1C", "^"), (23, "#142F52", "D")]:
    sub = d6[d6["bit_no"] == bno]
    ax2.plot(sub["bit_cum_hr"], sub["rop_mh"], f"{mk}-", color=col, lw=1.8, ms=5.5, label=f"Bit #{bno}")
ax2.set_xlabel("Cumulative Rotating Hours on Bit (h)")
ax2.set_ylabel("Actual Interval ROP (m/h)")
ax2.set_title('B. Observed Bit Dulling Effect in 6" Reservoir Hole')
ax2.grid(True, alpha=0.3)
ax2.legend(frameon=False, fontsize=8.5)

fig.suptitle("Figure 3: Bit-Run Performance & Direct Evidence of Bit Wear Impact on ROP", fontsize=11.5, fontweight="bold", color="#142F52")
plt.savefig(OUT_DIR / "fig3_bit_runs_and_wear.png", dpi=220, bbox_inches="tight")
plt.close()

print("Generated Fig 1, Fig 2, and Fig 3 successfully.")
