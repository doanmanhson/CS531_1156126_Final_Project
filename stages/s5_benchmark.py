"""Stage s5 (Python part): fair benchmark of alpha against standard models.

Called by stages/s5_classify.m, which writes results/s5_input.csv:
  one row per cycle: cycle, group (H/PS/GL), session, y (1 = PS, 0 = H, NaN = GL),
  mean |current| and mean temperature per joint, log alpha per joint, the paper's
  rule (any alpha >= Omega) and the outer CV folds fold_r01..fold_rNN. The folds
  are produced in MATLAB, so s5 and s7 use exactly the same splits.

Benchmark (H vs PS cycles):
  * models: logistic regression, k-NN, SVM-RBF, decision tree, random forest,
    gradient boosting, MLP, Gaussian naive Bayes (supervised) and Isolation Forest
    (one-class, fitted on healthy training cycles only); the paper's rule as reference
  * feature sets: raw (|I| + T), current (|I| only), alpha (log alpha), both (raw + alpha)
  * every supervised model is tuned with the same procedure: grid search with an
    inner stratified 5-fold CV inside each outer training fold (nested CV)
  * outer CV: the MATLAB folds (R repetitions x 5 folds); temporal hold-out:
    tune and train on session 1, test on session 2
  * metrics: AUC (main), F1 and balanced accuracy at the model's default threshold
  * tests against logistic regression on alpha: Nadeau-Bengio corrected t-test on
    the per-fold AUCs (CV) and DeLong test (hold-out), Holm-adjusted

Writes results/classification_compare.csv, classification_params.csv and
results/figures/s5_model_comparison.png.

Usage: python stages/s5_benchmark.py <results folder> [n_repeats] [n_jobs]
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 7
REFERENCE = ("logreg", "alpha")
FEATURE_SETS = ["raw", "current", "alpha", "both"]

# name: (label, family, estimator, parameter grid). Scaling sits inside the
# pipeline, so it is fitted on the training part of every split only.
MODELS = {
    "logreg": ("Logistic regression", "supervised",
               make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
               {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}),
    "knn": ("k-NN", "supervised",
            make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [3, 5, 9, 15, 25]}),
    "svm": ("SVM (RBF)", "supervised",
            make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
            {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]}),
    "tree": ("Decision tree", "supervised",
             DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
             {"max_depth": [2, 3, 5, None], "min_samples_leaf": [1, 5]}),
    "rf": ("Random forest", "supervised",
           RandomForestClassifier(n_estimators=60, class_weight="balanced", random_state=SEED),
           {"max_depth": [3, None], "min_samples_leaf": [1, 5]}),
    "gb": ("Gradient boosting", "supervised",
           HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=SEED),
           {"learning_rate": [0.05, 0.2], "max_depth": [2, 4]}),
    "mlp": ("MLP (1 hidden layer)", "supervised",
            make_pipeline(StandardScaler(), MLPClassifier(solver="lbfgs", max_iter=1000, random_state=SEED)),
            {"mlpclassifier__hidden_layer_sizes": [(16,)], "mlpclassifier__alpha": [1e-2, 1]}),
    "nb": ("Naive Bayes", "supervised", GaussianNB(), {"var_smoothing": [1e-9, 1e-5, 1e-2]}),
    "iforest": ("Isolation Forest", "one-class", None, None),
}


# ------------------------------------------------------------------ data
def load(results):
    df = pd.read_csv(os.path.join(results, "s5_input.csv"))
    cols = {
        "current": [c for c in df.columns if c.startswith("meanAbsI_")],
        "temp": [c for c in df.columns if c.startswith("meanT_")],
        "alpha": [c for c in df.columns if c.startswith("logAlpha_")],
    }
    X = {
        "raw": df[cols["current"] + cols["temp"]].to_numpy(float),
        "current": df[cols["current"]].to_numpy(float),
        "alpha": df[cols["alpha"]].to_numpy(float),
    }
    X["both"] = np.hstack([X["alpha"], X["raw"]])
    folds = df[[c for c in df.columns if c.startswith("fold_r")]].to_numpy(int)
    return df, X, folds


# ------------------------------------------------------------- one fit
def fit_score(name, X, y, tr, te):
    """Tune (nested CV) and fit on rows tr, score rows te.
    Returns scores, hard predictions on te and the chosen parameters."""
    if name == "iforest":                               # one-class: healthy training cycles only
        H = X[tr & (y == 0)]
        f = IsolationForest(n_estimators=200, max_samples=min(64, len(H)), random_state=SEED).fit(H)
        thr = np.quantile(-f.score_samples(H), 0.95)   # alarm above the healthy 95th percentile
        s = -f.score_samples(X[te])
        return s, (s > thr).astype(int), "fixed (no labels to tune)"
    _, _, est, grid = MODELS[name]
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(clone(est), grid, scoring="roc_auc", cv=inner, n_jobs=1).fit(X[tr], y[tr])
    m = gs.best_estimator_
    s = m.decision_function(X[te]) if hasattr(m, "decision_function") else m.predict_proba(X[te])[:, 1]
    return s, m.predict(X[te]), ", ".join(f"{k.split('__')[-1]}={v}" for k, v in gs.best_params_.items())


def run_split(name, fs, X, y, tr, te):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return fit_score(name, X[fs], y, tr, te)


# ---------------------------------------------------------- statistics
def delong(y, s1, s2=None):
    """DeLong et al. (1988). One score: (AUC, SE). Two scores: (AUC1 - AUC2, two-sided p)."""
    S = np.column_stack([s1] if s2 is None else [s1, s2])
    pos, neg = S[y == 1], S[y == 0]
    m, n = len(pos), len(neg)
    V10 = np.empty((m, S.shape[1])); V01 = np.empty((n, S.shape[1]))
    for j in range(S.shape[1]):
        psi = (pos[:, j][:, None] > neg[:, j][None, :]) + 0.5 * (pos[:, j][:, None] == neg[:, j][None, :])
        V10[:, j] = psi.mean(1); V01[:, j] = psi.mean(0)
    auc = V10.mean(0)
    cov = np.atleast_2d(np.cov(V10, rowvar=False)) / m + np.atleast_2d(np.cov(V01, rowvar=False)) / n
    if s2 is None:
        return auc[0], float(np.sqrt(cov[0, 0]))
    d = auc[0] - auc[1]
    v = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if v <= 0:
        return d, float(d == 0)
    return d, float(2 * stats.norm.sf(abs(d) / np.sqrt(v)))


def nadeau_bengio(diffs, ratio):
    """Corrected resampled t-test (Nadeau & Bengio 2003); ratio = n_test / n_train."""
    diffs = np.asarray(diffs, float)
    J = len(diffs)
    d = diffs.mean()
    v = diffs.var(ddof=1) * (1 / J + ratio)
    if v == 0:
        return d, float(d == 0)
    return d, float(2 * stats.t.sf(abs(d / np.sqrt(v)), J - 1))


def holm(p):
    """Holm-Bonferroni step-down adjusted p-values (NaN entries are left out)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    ps = p[ok]
    o = np.argsort(ps)
    m = len(ps)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * ps[o]))
    tmp = np.empty(m); tmp[o] = adj
    out[ok] = tmp
    return out


# ---------------------------------------------------------------- main
def main(results, n_rep=None, n_jobs=-1):
    t0 = time.time()
    df, Xall, folds_all = load(results)
    use = df["group"].isin(["H", "PS"]).to_numpy()
    y = df.loc[use, "y"].to_numpy(int)
    X = {k: v[use] for k, v in Xall.items()}
    folds = folds_all[use]
    R = folds.shape[1] if n_rep is None else min(int(n_rep), folds.shape[1])
    K = int(folds.max())
    ses = df.loc[use, "session"].to_numpy(int)
    trH, teH = ses == 1, ses == 2
    rule = df.loc[use, "rule"].to_numpy(float)
    combos = [(m, fs) for m in MODELS for fs in FEATURE_SETS]

    # all fits (outer CV folds + hold-out) in parallel
    jobs = [(m, fs, r, f) for (m, fs) in combos for r in range(R) for f in range(1, K + 1)]
    jobs += [(m, fs, -1, 0) for (m, fs) in combos]

    def split(r, f):
        if r < 0:
            return trH, teH
        return folds[:, r] != f, folds[:, r] == f

    out = Parallel(n_jobs=n_jobs)(delayed(run_split)(m, fs, X, y, *split(r, f)) for (m, fs, r, f) in jobs)
    res = dict(zip(jobs, out))

    rows, fold_auc, ho_score, params = [], {}, {}, []
    for (m, fs) in combos:
        label, family = MODELS[m][0], MODELS[m][1]
        aucs, f1s, bals = [], [], []
        for r in range(R):
            score = np.full(len(y), np.nan); pred = np.zeros(len(y), int)
            for f in range(1, K + 1):
                te = folds[:, r] == f
                s, p, _ = res[(m, fs, r, f)]
                score[te], pred[te] = s, p
                aucs.append(roc_auc_score(y[te], s))
            f1s.append(f1_score(y, pred)); bals.append(balanced_accuracy_score(y, pred))
        fold_auc[(m, fs)] = np.array(aucs)
        s, p, prm = res[(m, fs, -1, 0)]
        ho_score[(m, fs)] = s
        a, se = delong(y[teH], s)
        rows.append(dict(model=f"{m}_{fs}", name=m, label=label, family=family, features=fs,
                         AUC_cv=np.mean(aucs), AUC_cv_sd=np.std(aucs, ddof=1),
                         F1_cv=np.mean(f1s), balAcc_cv=np.mean(bals),
                         AUC_ho=a, AUC_ho_lo=a - 1.96 * se, AUC_ho_hi=a + 1.96 * se,
                         F1_ho=f1_score(y[teH], p), balAcc_ho=balanced_accuracy_score(y[teH], p),
                         sens_ho=np.mean(p[y[teH] == 1]), spec_ho=1 - np.mean(p[y[teH] == 0]),
                         params_ho=prm))
        for r in range(R):
            for f in range(1, K + 1):
                params.append(dict(model=f"{m}_{fs}", repeat=r + 1, fold=f, params=res[(m, fs, r, f)][2]))
    T = pd.DataFrame(rows)

    # paper's rule: no fitting, reference row without a test
    ra = [roc_auc_score(y[folds[:, r] == f], rule[folds[:, r] == f]) for r in range(R) for f in range(1, K + 1)]
    a, se = delong(y[teH], rule[teH])
    pr = (rule[teH] > 0).astype(int)
    T = pd.concat([pd.DataFrame([dict(
        model="rule", name="rule", label="Paper rule (any α ≥ Ω)", family="reference", features="alpha",
        AUC_cv=np.mean(ra), AUC_cv_sd=np.std(ra, ddof=1),
        F1_cv=f1_score(y, (rule > 0).astype(int)), balAcc_cv=balanced_accuracy_score(y, (rule > 0).astype(int)),
        AUC_ho=a, AUC_ho_lo=a - 1.96 * se, AUC_ho_hi=a + 1.96 * se,
        F1_ho=f1_score(y[teH], pr), balAcc_ho=balanced_accuracy_score(y[teH], pr),
        sens_ho=np.mean(pr[y[teH] == 1]), spec_ho=1 - np.mean(pr[y[teH] == 0]), params_ho="fixed")]), T],
        ignore_index=True)

    # tests against the reference (logistic regression on alpha)
    ref = REFERENCE
    dcv, pcv, dho, pho = [], [], [], []
    for _, r in T.iterrows():
        key = (r["name"], r["features"])
        if r["name"] == "rule" or key == ref:
            dcv.append(np.nan); pcv.append(np.nan); dho.append(np.nan); pho.append(np.nan)
            continue
        d, p = nadeau_bengio(fold_auc[ref] - fold_auc[key], 1 / (K - 1))
        dcv.append(d); pcv.append(p)
        d, p = delong(y[teH], ho_score[ref], ho_score[key])
        dho.append(d); pho.append(p)
    T["dAUC_cv"], T["p_cv"], T["p_cv_holm"] = dcv, pcv, holm(pcv)
    T["dAUC_ho"], T["p_ho"], T["p_ho_holm"] = dho, pho, holm(pho)
    T["is_reference"] = [(n, f) == ref for n, f in zip(T["name"], T["features"])]

    T.to_csv(os.path.join(results, "classification_compare.csv"), index=False)
    pd.DataFrame(params).to_csv(os.path.join(results, "classification_params.csv"), index=False)
    plot(T, os.path.join(results, "figures", "s5_model_comparison.png"))
    plot_roc(T, y[teH], {k: res[k + (-1, 0)][:2] for k in combos}, rule[teH],
             os.path.join(results, "figures", "s5_roc_confusion.png"))
    best_cv = T.loc[T["AUC_cv"].idxmax()]
    best_ho = T.loc[T["AUC_ho"].idxmax()]
    print(f"s5 (Python): {len(combos)} model x feature combinations, nested CV {R}x{K}-fold + hold-out, "
          f"{time.time() - t0:.0f} s")
    print(f"s5 (Python): best CV AUC {best_cv['label']} [{best_cv['features']}] {best_cv['AUC_cv']:.3f}; "
          f"best hold-out AUC {best_ho['label']} [{best_ho['features']}] {best_ho['AUC_ho']:.3f}; "
          f"reference logistic [alpha] CV {T.loc[T.is_reference, 'AUC_cv'].item():.3f}, "
          f"hold-out {T.loc[T.is_reference, 'AUC_ho'].item():.3f}")


# -------------------------------------------------------------- figure
def plot(T, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Arial"
    order = [m for m in MODELS]
    labels = [MODELS[m][0] for m in order]
    fs_lab = ["raw\n(|I|+T)", "current\n(|I|)", "alpha\n(log α)", "both\n(raw+α)"]
    fig, axes = plt.subplots(1, 2, figsize=(16.4 / 2.54, 9.0 / 2.54), dpi=300, sharey=True)
    for ax, col, pcol, title in zip(axes, ["AUC_cv", "AUC_ho"], ["p_cv_holm", "p_ho_holm"],
                                    ["Cross-validation (mean AUC)", "Hold-out morning → afternoon (AUC)"]):
        M = np.full((len(order), 4), np.nan); S = np.full((len(order), 4), "", dtype=object)
        for i, m in enumerate(order):
            for j, fs in enumerate(FEATURE_SETS):
                r = T[(T["name"] == m) & (T["features"] == fs)].iloc[0]
                M[i, j] = r[col]
                if r[pcol] < 0.05:                     # * worse, + better than the reference
                    S[i, j] = "*" if r["dAUC_" + col[-2:]] > 0 else "+"
        im = ax.imshow(M, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ref = (order[i], FEATURE_SETS[j]) == REFERENCE
                txt = f"{M[i, j]:.2f}" + S[i, j]
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                        color="white" if M[i, j] > 0.82 else "#222222", weight="bold" if ref else "normal")
                if ref:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#C0392B", lw=1.4))
        ax.set_xticks(range(4)); ax.set_xticklabels(fs_lab, fontsize=6.5)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=7.5)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    fig.text(0.01, 0.005, "* significantly worse, + significantly better than logistic regression on α (red box); Holm-adjusted p < 0.05",
             fontsize=6.3, color="#444444")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_roc(T, y, ho, rule, path):
    """Hold-out ROC curves of the reference, the paper rule and the best raw / combined / one-class models,
    and confusion matrices (default threshold) of the reference and of the best raw-feature model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, confusion_matrix
    plt.rcParams["font.family"] = "Arial"
    sup = T[(T["family"] != "reference") & (T["name"] != "iforest")]
    braw = sup[sup["features"] == "raw"].sort_values("AUC_cv").iloc[-1]
    bboth = sup[sup["features"] == "both"].sort_values("AUC_ho").iloc[-1]
    curves = [(REFERENCE, "#C0392B", "-", 1.8), ((braw["name"], "raw"), "#7F8C8D", "--", 1.2),
              ((bboth["name"], "both"), "#2E7D4F", "-", 1.2), (("iforest", "current"), "#8E6BB5", ":", 1.4)]
    fig, axes = plt.subplots(1, 3, figsize=(16.4 / 2.54, 5.6 / 2.54), dpi=300,
                             gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    ax = axes[0]
    fr, tr, _ = roc_curve(y, rule)
    ax.plot(fr, tr, color="#B5651D", lw=1.2, ls="-.", label=f"Paper rule ({T.loc[T.name == 'rule', 'AUC_ho'].item():.2f})")
    for key, c, ls, lw in curves:
        r = T[(T["name"] == key[0]) & (T["features"] == key[1])].iloc[0]
        fr, tr, _ = roc_curve(y, ho[key][0])
        ax.plot(fr, tr, color=c, ls=ls, lw=lw, label=f"{r['label']} [{key[1]}] ({r['AUC_ho']:.2f})")
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.6)
    ax.set_xlabel("false-positive rate (1 − specificity)", fontsize=6.5)
    ax.set_ylabel("true-positive rate (sensitivity)", fontsize=6.5)
    ax.set_title("(a) ROC on the hold-out session (AUC)", fontsize=7)
    ax.legend(fontsize=5, loc="lower right", frameon=False)
    ax.tick_params(labelsize=6); ax.set_aspect("equal")
    for ax, key, tag in [(axes[1], REFERENCE, "b"), (axes[2], (braw["name"], "raw"), "c")]:
        r = T[(T["name"] == key[0]) & (T["features"] == key[1])].iloc[0]
        C = confusion_matrix(y, ho[key][1], labels=[0, 1])
        ax.imshow(C / C.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                frac = C[i, j] / C[i].sum()
                ax.text(j, i, f"{C[i, j]}\n({frac:.0%})", ha="center", va="center", fontsize=6.5,
                        color="white" if frac > 0.6 else "#222222")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["H", "PS"], fontsize=6.5)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["H", "PS"], fontsize=6.5)
        ax.set_xlabel("predicted", fontsize=6.5); ax.set_ylabel("true", fontsize=6.5)
        ax.set_title(f"({tag}) {r['label']} [{key[1]}]\nbal. acc. {r['balAcc_ho']:.2f}", fontsize=6.5)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1] if len(a) > 1 else None, int(a[2]) if len(a) > 2 else -1)
