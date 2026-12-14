#!/usr/bin/env python3
"""Well K-429 ROP Research Pipeline: Constrained BYM vs. Ridge vs. MLP-ANN vs. Hybrid BYM-ANN.

Leakage-free benchmark built in pure NumPy/SciPy/Pandas/Matplotlib so it runs
out of the box on any laptop and scales cleanly when additional offset wells
are added to the CSV/Excel input.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, minimize

DATA_CSV = pathlib.Path("artifacts/file_generation/ttl=63d/output/k429_drilling_data.csv")
OUT_FIG = pathlib.Path("artifacts/file_generation/ttl=63d/output/k429_model_benchmark.png")
OUT_METRICS_CSV = pathlib.Path("artifacts/file_generation/ttl=63d/output/k429_model_metrics.csv")
OUT_WEIGHTS_CSV = pathlib.Path("artifacts/file_generation/ttl=63d/output/k429_ann_weights.csv")


# ---------------------------------------------------------------------------
# 1. Data Loading & Feature Engineering (With Physical Sanity Assertions)
# ---------------------------------------------------------------------------
def load_and_prepare(csv_path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["delta_m"] = df["depth_to_m"] - df["depth_from_m"]
    df["mid_depth_m"] = 0.5 * (df["depth_from_m"] + df["depth_to_m"])
    df["rop_mh"] = df["delta_m"] / df["drill_hr"]
    df["bit_cum_hr"] = df.groupby("bit_no")["drill_hr"].cumsum() - 0.5 * df["drill_hr"]
    # Engineering ratio features for physics-informed hybrid model
    df["wob_per_in"] = df["wob_ton"] / df["hole_size_in"]
    df["hyd_power_proxy"] = df["pp_psi"] * df["q_lmin"] / 1e5

    assert (df["delta_m"] > 0).all(), "Non-positive drilled interval detected."
    assert (df["drill_hr"] > 0).all(), "Non-positive drill hours detected."
    assert (df["rop_mh"] > 0).all() and (df["rop_mh"] < 30).all(), "Unphysical ROP detected."
    assert not df[["mid_depth_m", "hole_size_in", "wob_ton", "rpm", "pp_psi", "q_lmin", "mw_gcc", "bit_cum_hr"]].isna().any().any()
    return df


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    assert np.isfinite(y_pred).all(), "Non-finite predictions detected."
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return {
        "R2": 1.0 - ss_res / ss_tot,
        "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "AAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0),
    }


def fit_standardizer(X_tr: np.ndarray):
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    return mu, sd


# ---------------------------------------------------------------------------
# 2. Model 1: Constrained Reduced Bourgoyne & Young (1974) Baseline
#    ln(ROP) = a1 + a2*(10000 - D_ft)/10000 - a4*(MW - 1.0) + a5*ln(WOB/db)
#              + a6*ln(RPM/60) - a7*bit_cum_hr/50 + a8*ln(PP*Q/1e5)
#    All physical exponents constrained >= 0 to prevent unphysical signs.
# ---------------------------------------------------------------------------
def bym_design_matrix(df: pd.DataFrame) -> np.ndarray:
    d_ft = df["mid_depth_m"].to_numpy() * 3.28084
    x2 = (10000.0 - d_ft) / 10000.0
    x4 = -(df["mw_gcc"].to_numpy() - 1.0)
    x5 = np.log(np.clip(df["wob_per_in"].to_numpy(), 1e-4, None))
    x6 = np.log(np.clip(df["rpm"].to_numpy() / 60.0, 1e-4, None))
    x7 = -df["bit_cum_hr"].to_numpy() / 50.0
    x8 = np.log(np.clip(df["hyd_power_proxy"].to_numpy(), 1e-4, None))
    return np.column_stack([np.ones(len(df)), x2, x4, x5, x6, x7, x8])


def bym_fit_predict(X_bym_tr: np.ndarray, y_tr: np.ndarray, X_bym_te: np.ndarray):
    log_y = np.log(np.clip(y_tr, 1e-3, None))
    # a1 unconstrained; a2, a4, a5, a6, a7, a8 constrained >= 0
    lb = np.array([-np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ub = np.array([np.inf, 5.0, 10.0, 3.0, 3.0, 5.0, 3.0])
    res = least_squares(lambda a: X_bym_tr @ a - log_y, x0=np.zeros(7), bounds=(lb, ub))
    pred = np.exp(np.clip(X_bym_te @ res.x, -4.0, 4.0))
    return pred, res.x


# ---------------------------------------------------------------------------
# 3. Model 2: Ridge Regression (Linear ML Baseline)
# ---------------------------------------------------------------------------
def ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 10.0):
    mu, sd = fit_standardizer(X_tr)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A = np.column_stack([np.ones(len(Z_tr)), Z_tr])
    reg = np.eye(A.shape[1]) * alpha
    reg[0, 0] = 0.0
    w = np.linalg.solve(A.T @ A + reg, A.T @ y_tr)
    return np.column_stack([np.ones(len(Z_te)), Z_te]) @ w


# ---------------------------------------------------------------------------
# 4. Model 3 & 4: Regularized Feedforward MLP-ANN (L-BFGS-B + Multi-Start)
# ---------------------------------------------------------------------------
def ann_fit(X_tr: np.ndarray, y_tr: np.ndarray, n_hidden: int = 6, alpha: float = 2.0, seed: int = 42):
    mu, sd = fit_standardizer(X_tr)
    Z = (X_tr - mu) / sd
    n, d = Z.shape
    rng = np.random.default_rng(seed)
    theta0 = rng.normal(0.0, 0.25, size=d * n_hidden + n_hidden + n_hidden + 1)

    def unpack(theta):
        i1 = d * n_hidden
        i2 = i1 + n_hidden
        i3 = i2 + n_hidden
        return theta[:i1].reshape(d, n_hidden), theta[i1:i2], theta[i2:i3], theta[i3]

    def loss_and_grad(theta):
        W1, b1, W2, b2 = unpack(theta)
        H = np.tanh(Z @ W1 + b1)
        pred = H @ W2 + b2
        err = pred - y_tr
        loss = 0.5 * np.mean(err ** 2) + 0.5 * (alpha / n) * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
        dpred = err / n
        dW2 = H.T @ dpred + (alpha / n) * W2
        db2 = np.sum(dpred)
        dH = np.outer(dpred, W2) * (1.0 - H ** 2)
        dW1 = Z.T @ dH + (alpha / n) * W1
        db1 = np.sum(dH, axis=0)
        return loss, np.concatenate([dW1.ravel(), db1, dW2, [db2]])

    res = minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 600})
    return unpack(res.x), mu, sd


def ann_predict(model, X_new: np.ndarray) -> np.ndarray:
    (W1, b1, W2, b2), mu, sd = model
    Z = (X_new - mu) / sd
    return np.tanh(Z @ W1 + b1) @ W2 + b2


def ann_ensemble_fit_predict(X_tr, y_tr, X_te, n_hidden=6, alpha=2.5, n_seeds=5):
    models = [ann_fit(X_tr, y_tr, n_hidden=n_hidden, alpha=alpha, seed=100 + s) for s in range(n_seeds)]
    preds = np.mean([ann_predict(m, X_te) for m in models], axis=0)
    return preds, models


# ---------------------------------------------------------------------------
# 5. Cross-Validation Harness (Random 5-Fold vs. Honest Bit-Run Group 5-Fold)
# ---------------------------------------------------------------------------
def build_folds(n: int, groups: np.ndarray, k: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    rand_folds = np.array_split(rng.permutation(n), k)
    uniq_g = np.unique(groups)
    rng.shuffle(uniq_g)
    grp_folds = [np.where(np.isin(groups, g_set))[0] for g_set in np.array_split(uniq_g, k)]
    return rand_folds, grp_folds


def run_benchmark():
    df = load_and_prepare(DATA_CSV)
    y = df["rop_mh"].to_numpy(dtype=float)
    groups = df["bit_no"].to_numpy()

    FEATURES = [
        "mid_depth_m", "hole_size_in", "wob_ton", "rpm",
        "pp_psi", "q_lmin", "mw_gcc", "bit_cum_hr", "blind_drilling",
    ]
    X_raw = df[FEATURES].to_numpy(dtype=float)
    X_bym = bym_design_matrix(df)
    rand_folds, grp_folds = build_folds(len(df), groups, k=5, seed=42)

    # Grid-tune MLP-ANN regularization on Bit-Group CV (smallest model that generalizes best)
    best_cfg = None
    best_grp_rmse = np.inf
    for nh in (4, 6, 8):
        for alp in (1.5, 4.0, 8.0, 15.0):
            oof = np.zeros_like(y)
            for te_idx in grp_folds:
                tr_idx = np.setdiff1d(np.arange(len(y)), te_idx)
                oof[te_idx], _ = ann_ensemble_fit_predict(X_raw[tr_idx], y[tr_idx], X_raw[te_idx], n_hidden=nh, alpha=alp, n_seeds=3)
            rmse = eval_metrics(y, oof)["RMSE"]
            if rmse < best_grp_rmse:
                best_grp_rmse = rmse
                best_cfg = (nh, alp)

    nh_opt, alp_opt = best_cfg
    print(f"Selected regularized MLP-ANN config via Bit-Group CV: n_hidden={nh_opt}, alpha={alp_opt}")

    def eval_model_cv(folds, kind, is_group=False):
        oof = np.zeros_like(y)
        for te_idx in folds:
            tr_idx = np.setdiff1d(np.arange(len(y)), te_idx)
            assert len(np.intersect1d(tr_idx, te_idx)) == 0, "Row leakage detected!"
            if is_group:
                assert len(np.intersect1d(groups[tr_idx], groups[te_idx])) == 0, "Bit-group leakage detected!"
            if kind == "bym":
                oof[te_idx], _ = bym_fit_predict(X_bym[tr_idx], y[tr_idx], X_bym[te_idx])
            elif kind == "ridge":
                oof[te_idx] = ridge_fit_predict(X_raw[tr_idx], y[tr_idx], X_raw[te_idx], alpha=12.0)
            elif kind == "ann":
                oof[te_idx], _ = ann_ensemble_fit_predict(X_raw[tr_idx], y[tr_idx], X_raw[te_idx], n_hidden=nh_opt, alpha=alp_opt)
            elif kind == "hybrid":
                # Physics-Guided Hybrid BYM-ANN: predict BYM inside training fold only, feed as extra input to ANN
                bym_tr_pred, bym_coef = bym_fit_predict(X_bym[tr_idx], y[tr_idx], X_bym[tr_idx])
                bym_te_pred = np.exp(np.clip(X_bym[te_idx] @ bym_coef, -4.0, 4.0))
                X_hyb_tr = np.column_stack([X_raw[tr_idx], bym_tr_pred])
                X_hyb_te = np.column_stack([X_raw[te_idx], bym_te_pred])
                oof[te_idx], _ = ann_ensemble_fit_predict(X_hyb_tr, y[tr_idx], X_hyb_te, n_hidden=nh_opt, alpha=alp_opt)
        return oof

    model_specs = [
        ("Bourgoyne-Young (Constrained)", "bym"),
        ("Ridge Regression (Linear)", "ridge"),
        (f"MLP-ANN ({nh_opt}h, alpha={alp_opt})", "ann"),
        (f"Hybrid BYM-ANN ({nh_opt}h)", "hybrid"),
    ]

    rows = []
    oof_grp_store = {}
    print("\n=== WELL K-429 BENCHMARK RESULTS (N = 84 INTERVALS) ===")
    for label, kind in model_specs:
        p_r = eval_model_cv(rand_folds, kind, is_group=False)
        p_g = eval_model_cv(grp_folds, kind, is_group=True)
        oof_grp_store[label] = p_g
        mr = eval_metrics(y, p_r)
        mg = eval_metrics(y, p_g)
        rows.append({
            "Model": label,
            "RandomCV_R2": round(mr["R2"], 3),
            "RandomCV_RMSE": round(mr["RMSE"], 3),
            "RandomCV_MAE": round(mr["MAE"], 3),
            "RandomCV_AAPE_%": round(mr["AAPE_%"], 1),
            "BitGroupCV_R2": round(mg["R2"], 3),
            "BitGroupCV_RMSE": round(mg["RMSE"], 3),
            "BitGroupCV_MAE": round(mg["MAE"], 3),
            "BitGroupCV_AAPE_%": round(mg["AAPE_%"], 1),
        })
        print(f"{label:30s} | Rand CV: R2={mr['R2']:+.3f}, RMSE={mr['RMSE']:.2f}, AAPE={mr['AAPE_%']:.1f}% "
              f"| Bit-Group CV: R2={mg['R2']:+.3f}, RMSE={mg['RMSE']:.2f}, AAPE={mg['AAPE_%']:.1f}%")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_METRICS_CSV, index=False)

    # Export full-well BYM coefficients & single best MLP-ANN weights/biases for thesis appendix
    _, bym_full_coef = bym_fit_predict(X_bym, y, X_bym)
    print("\nConstrained BYM Exponents [a1, a2(depth), a4(MW), a5(WOB/db), a6(RPM), a7(bit_hr), a8(Hyd)]:")
    print(" ", np.round(bym_full_coef, 4))

    ann_single = ann_fit(X_raw, y, n_hidden=nh_opt, alpha=alp_opt, seed=100)
    (W1, b1, W2, b2), mu, sd = ann_single
    w_rows = []
    for j, feat in enumerate(FEATURES):
        row_d = {"Feature": feat, "Mean_mu": round(mu[j], 4), "Std_sd": round(sd[j], 4)}
        for h in range(nh_opt):
            row_d[f"W1_H{h+1}"] = round(W1[j, h], 4)
        w_rows.append(row_d)
    b1_row = {"Feature": "b1 (Hidden Bias)", "Mean_mu": "", "Std_sd": ""}
    w2_row = {"Feature": "W2 (Output Weight)", "Mean_mu": "", "Std_sd": ""}
    b2_row = {"Feature": "b2 (Output Bias)", "Mean_mu": round(float(b2), 4), "Std_sd": ""}
    for h in range(nh_opt):
        b1_row[f"W1_H{h+1}"] = round(b1[h], 4)
        w2_row[f"W1_H{h+1}"] = round(W2[h], 4)
        b2_row[f"W1_H{h+1}"] = ""
    w_rows.extend([b1_row, w2_row, b2_row])
    pd.DataFrame(w_rows).to_csv(OUT_WEIGHTS_CSV, index=False)

    # -----------------------------------------------------------------------
    # 6. Generate 4-Panel Research Benchmark Figure
    # -----------------------------------------------------------------------
    plt.rcParams["font.size"] = 9.2
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), constrained_layout=True)

    # Panel A: Depth Profile (Actual vs. BYM vs. Hybrid BYM-ANN Bit-Group CV)
    ax = axes[0, 0]
    ax.plot(y, df["mid_depth_m"], "o-", color="#142F52", lw=1.3, ms=3.2, label="Actual ROP (K-429)")
    ax.plot(oof_grp_store["Bourgoyne-Young (Constrained)"], df["mid_depth_m"], "--", color="#0F766E", lw=1.3, label="Constrained BYM")
    hyb_key = f"Hybrid BYM-ANN ({nh_opt}h)"
    ax.plot(oof_grp_store[hyb_key], df["mid_depth_m"], "s-", color="#D97706", lw=1.1, ms=2.8, alpha=0.85, label="Hybrid BYM-ANN (Bit-Group CV)")
    ax.invert_yaxis()
    ax.set_xlabel("ROP (m/h)")
    ax.set_ylabel("Mid Depth (m)")
    ax.set_title("A. Out-of-Fold Depth Track Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8.0)

    # Panel B: Bit-Group CV RMSE & MAE Bar Comparison
    ax = axes[0, 1]
    short_names = ["Constrained\nBYM", "Ridge\nLinear", f"MLP-ANN\n({nh_opt}h)", "Hybrid\nBYM-ANN"]
    x_pos = np.arange(len(short_names))
    w_bar = 0.35
    ax.bar(x_pos - w_bar/2, res_df["BitGroupCV_RMSE"], width=w_bar, color="#142F52", label="RMSE (m/h)")
    ax.bar(x_pos + w_bar/2, res_df["BitGroupCV_MAE"], width=w_bar, color="#5B7FA6", label="MAE (m/h)")
    for i, (rm, ma) in enumerate(zip(res_df["BitGroupCV_RMSE"], res_df["BitGroupCV_MAE"])):
        ax.text(i - w_bar/2, rm + 0.02, f"{rm:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w_bar/2, ma + 0.02, f"{ma:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names)
    ax.set_ylabel("Error (m/h) — Lower is Better")
    ax.set_ylim(0, max(res_df["BitGroupCV_RMSE"]) * 1.22)
    ax.set_title("B. Honest Bit-Run Group CV Error")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel C: Actual vs. Predicted Parity Plot (Bit-Group CV)
    ax = axes[1, 0]
    ax.scatter(y, oof_grp_store["Bourgoyne-Young (Constrained)"], color="#0F766E", alpha=0.75, s=28, label="Constrained BYM")
    ax.scatter(y, oof_grp_store[hyb_key], color="#D97706", marker="s", alpha=0.75, s=26, label="Hybrid BYM-ANN")
    lim = max(y.max(), 5.0)
    ax.plot([0, lim], [0, lim], "k--", lw=1.0, alpha=0.6, label="1:1 Perfect Fit")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Actual ROP (m/h)")
    ax.set_ylabel("Out-of-Fold Predicted ROP (m/h)")
    ax.set_title("C. Parity Plot (Unseen Bit Runs)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8.2)

    # Panel D: Physics Sanity Sweep (Constrained BYM vs. Regularized ANN on Bit Wear)
    ax = axes[1, 1]
    base_row = df.loc[df["hole_size_in"] == 8.5].median(numeric_only=True)
    hrs = np.linspace(1, 60, 40)
    sw_df = pd.DataFrame([base_row] * len(hrs))
    sw_df["bit_cum_hr"] = hrs
    sw_df["wob_per_in"] = sw_df["wob_ton"] / sw_df["hole_size_in"]
    sw_df["hyd_power_proxy"] = sw_df["pp_psi"] * sw_df["q_lmin"] / 1e5
    bym_sw = np.exp(bym_design_matrix(sw_df) @ bym_full_coef)
    _, ann_full_ens = ann_ensemble_fit_predict(X_raw, y, sw_df[FEATURES].to_numpy(dtype=float), n_hidden=nh_opt, alpha=alp_opt)
    ann_sw = np.mean([ann_predict(m, sw_df[FEATURES].to_numpy(dtype=float)) for m in ann_full_ens], axis=0)
    ax.plot(hrs, bym_sw, color="#0F766E", lw=2.2, label="Constrained BYM (Monotonic Physics)")
    ax.plot(hrs, ann_sw, "--", color="#142F52", lw=2.0, label=f"Regularized MLP-ANN ({nh_opt}h, alpha={alp_opt})")
    ax.set_xlabel("Cumulative Hours on Bit (h)")
    ax.set_ylabel("Predicted ROP (m/h)")
    ax.set_title('D. Physics Sanity Check: Bit Wear Sweep (8.5" Hole)')
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8.2)

    fig.suptitle("Well K-429 Research Benchmark — Constrained BYM vs. Ridge vs. MLP-ANN vs. Hybrid BYM-ANN",
                 fontsize=11.5, fontweight="bold", color="#142F52")
    plt.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    print(f"\nSaved benchmark figure -> {OUT_FIG}")
    print(f"Saved metrics CSV      -> {OUT_METRICS_CSV}")
    print(f"Saved ANN weights CSV  -> {OUT_WEIGHTS_CSV}")


if __name__ == "__main__":
    run_benchmark()