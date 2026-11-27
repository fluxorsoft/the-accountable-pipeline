"""Chapter 25: synthetic customers for safe sharing, and the three checks that decide whether they may leave.

    python labs/ch25/synthetic.py --project pw-test [--rows 50000]

An outside agency wants to try its own churn model on our customers. Real rows must not leave the company, so we
send invented ones that behave like them. The method is a Gaussian copula, in plain numpy so every step is visible:
  1. each column is turned into a normal score through its own ranks (missing values get their own flag column);
  2. the correlations between those scores are measured;
  3. new correlated scores are drawn at random and turned back into values through each column's real quantiles.
No row is ever copied; but a method can still leak, so three checks follow:
  - fidelity: does each column look the same (KS for numbers, total variation for categories)?
  - usefulness: does a model trained on synthetic rows still work on REAL test weeks?
  - privacy: does any synthetic row copy a real one, or sit closer to the real rows than real rows sit to each other?
Writes the synthetic table to gs://<project>-gift-vertex/synthetic/ only if all three pass.
"""
import argparse
import io

import numpy as np
import pandas as pd
import xgboost as xgb
from google.cloud import storage
from scipy import stats
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--until", default="2026-08-10")
ap.add_argument("--rows", type=int, default=50000)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

gcs = storage.Client(project=a.project)
bucket = gcs.bucket(f"{a.project}-gift-vertex")
df = pd.read_parquet(io.BytesIO(bucket.blob(f"snapshots/lapse_until_{a.until}.parquet").download_as_bytes()))
train_real = df[df["snapshot_date"] < "2026-06-01"].drop(columns=["customer_id", "snapshot_date"])
test_real = df[df["snapshot_date"] >= "2026-06-01"].drop(columns=["customer_id", "snapshot_date"])
src = train_real.sample(a.rows, random_state=a.seed).reset_index(drop=True)  # what the synthesiser learns from
holdout = train_real.drop(src.index, errors="ignore").sample(a.rows, random_state=a.seed + 1)
CAT = ["country", "loyalty_tier", "email_opt_in", "lapsed"]
NUM = [c for c in src.columns if c not in CAT]
print(f"learning from {len(src)} real training rows: {len(NUM)} numeric and {len(CAT)} categorical columns")

# 1. every column to a normal score
z, meta = {}, {}
for c in NUM:
    v = src[c].astype(float)
    miss = v.isna()
    meta[c] = {"sorted": np.sort(v[~miss].values), "missing": miss.mean()}
    r = v.rank(method="average") / ((~miss).sum() + 1)  # rank among the values that exist, not among all rows
    z[c] = stats.norm.ppf(r.fillna(0.5)).astype(float)
    if miss.any():
        z[c + "__missing"] = np.where(miss, 1.0, -1.0) + rng.normal(0, 0.05, len(v))
for c in CAT:
    v = src[c].astype(str)
    freq = v.value_counts(normalize=True)
    edges = np.concatenate([[0], freq.cumsum().values])
    meta[c] = {"levels": list(freq.index), "edges": edges}
    lo = v.map(dict(zip(freq.index, edges[:-1], strict=True))).astype(float)
    hi = v.map(dict(zip(freq.index, edges[1:], strict=True))).astype(float)
    z[c] = stats.norm.ppf(np.clip(lo + (hi - lo) * rng.uniform(size=len(v)), 1e-6, 1 - 1e-6))
Z = pd.DataFrame(z)

# 2. correlations, 3. new scores back to values
corr = np.corrcoef(Z.values, rowvar=False)
draws = pd.DataFrame(rng.multivariate_normal(np.zeros(len(Z.columns)), corr, size=a.rows), columns=Z.columns)
syn = pd.DataFrame(index=range(a.rows))
u = pd.DataFrame(stats.norm.cdf(draws.values), columns=draws.columns)
for c in NUM:
    s = meta[c]["sorted"]
    vals = np.quantile(s, u[c].values, method="inverted_cdf") if len(s) else np.full(a.rows, np.nan)
    if c + "__missing" in draws:
        vals = np.where(draws[c + "__missing"] > 0, np.nan, vals)
    syn[c] = vals
for c in CAT:
    idx = np.clip(np.searchsorted(meta[c]["edges"], u[c].values, side="right") - 1, 0, len(meta[c]["levels"]) - 1)
    syn[c] = np.array(meta[c]["levels"])[idx]
syn["lapsed"] = syn["lapsed"].map({"True": 1, "False": 0, "1": 1, "0": 0}).astype(int)
syn["email_opt_in"] = syn["email_opt_in"].map({"True": True, "False": False})
src_c = src.copy()
src_c["lapsed"] = src_c["lapsed"].astype(int)
print(f"generated {len(syn)} synthetic rows")

# check 1: fidelity
ks = {c: stats.ks_2samp(src[c].dropna(), syn[c].dropna()).statistic for c in NUM}
tv = {c: 0.5 * (src_c[c].astype(str).value_counts(normalize=True)
                .subtract(syn[c].astype(str).value_counts(normalize=True), fill_value=0).abs().sum()) for c in CAT}
corr_gap = np.abs(src[NUM].corr().values - syn[NUM].corr().values)
worst_ks = max(ks, key=ks.get)
print(f"\n1. fidelity: worst KS {ks[worst_ks]:.3f} ({worst_ks}), median KS {np.median(list(ks.values())):.3f}; "
      f"worst category gap {max(tv.values()):.3f}; correlations differ by {np.nanmean(corr_gap):.3f} on average")
print(f"   lapse rate real {src_c['lapsed'].mean():.3f}, synthetic {syn['lapsed'].mean():.3f}")
fidelity_ok = ks[worst_ks] < 0.1 and max(tv.values()) < 0.05


# check 2: usefulness on REAL test weeks
def fit_score(train):
    x = pd.get_dummies(train.drop(columns=["lapsed"]), columns=["country", "loyalty_tier"], dtype=float).astype(float)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, n_jobs=4,
                          random_state=a.seed).fit(x, train["lapsed"].astype(int))
    xt = pd.get_dummies(test_real.drop(columns=["lapsed"]), columns=["country", "loyalty_tier"], dtype=float) \
        .reindex(columns=x.columns, fill_value=0.0).astype(float)
    return roc_auc_score(test_real["lapsed"].astype(int), m.predict_proba(xt)[:, 1])


auc_real, auc_syn = fit_score(src_c), fit_score(syn)
print(f"\n2. usefulness on {len(test_real)} REAL test rows: trained on real {auc_real:.4f}, "
      f"trained on synthetic {auc_syn:.4f} ({auc_syn / auc_real:.0%} of the real-data score)")
useful_ok = auc_syn >= 0.9 * auc_real


# check 3: privacy
def scaled(d):
    x = pd.get_dummies(d.drop(columns=["lapsed"]), columns=["country", "loyalty_tier"], dtype=float).astype(float)
    return x


xs, xr, xh = scaled(syn), scaled(src_c), scaled(holdout.assign(lapsed=holdout["lapsed"].astype(int)))
cols = sorted(set(xs.columns) | set(xr.columns) | set(xh.columns))
xs, xr, xh = (m.reindex(columns=cols, fill_value=0.0) for m in (xs, xr, xh))
mu, sd = xr.mean(), xr.std().replace(0, 1)
xs, xr, xh = ((m - mu) / sd for m in (xs, xr, xh))
xs, xr, xh = (m.fillna(0).values for m in (xs, xr, xh))
exact = pd.merge(syn.astype(str), src_c.astype(str), how="inner").shape[0]
sample = rng.choice(len(xs), 2000, replace=False)


def dcr(a_, b_):  # distance from each row of a_ to its closest row in b_
    out = []
    for i in range(0, len(a_), 250):
        d = ((a_[i:i + 250, None, :] - b_[None, :, :]) ** 2).sum(-1)
        out.append(np.sqrt(d.min(1)))
    return np.concatenate(out)


ref = xr[rng.choice(len(xr), 10000, replace=False)]
d_syn = dcr(xs[sample], ref)
d_hold = dcr(xh[rng.choice(len(xh), 2000, replace=False)], ref)
print(f"\n3. privacy: {exact} synthetic rows identical to a real one; distance to the closest real row: synthetic "
      f"median {np.median(d_syn):.2f} (5th percentile {np.percentile(d_syn, 5):.2f}), real rows not used "
      f"median {np.median(d_hold):.2f} (5th percentile {np.percentile(d_hold, 5):.2f})")
private_ok = exact == 0 and np.percentile(d_syn, 5) >= 0.8 * np.percentile(d_hold, 5)

verdict = fidelity_ok and useful_ok and private_ok
print(f"\nverdict: fidelity {'pass' if fidelity_ok else 'FAIL'}, usefulness {'pass' if useful_ok else 'FAIL'}, "
      f"privacy {'pass' if private_ok else 'FAIL'}: " + ("may be shared" if verdict else "do NOT share"))
if verdict:
    buf = io.BytesIO()
    syn.to_parquet(buf, index=False)
    path = f"synthetic/lapse_customers_{a.until}_{a.rows}.parquet"
    bucket.blob(path).upload_from_string(buf.getvalue())
    print(f"written to gs://{bucket.name}/{path} ({len(buf.getvalue()) / 1e6:.1f} MB)")
