# %%
# Params
in_dir = "data/morival/processed"
out_dir = "data/morival/eda_csr"
csr_npz = "methyl_matrix_5_cov_hg38_index0_csr.npz"
pos_parquet = "cpg_pos_5_cov_hg38_index0.parquet"
samples_parquet = "samples.parquet"
n_positions = 20_000
n_samples = 200
seed = 42


# %%
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import load_npz

Path(out_dir).mkdir(parents=True, exist_ok=True)
(Path(out_dir) / "figs").mkdir(exist_ok=True)
rng = np.random.default_rng(seed)
pd.set_option("display.max_rows", 20)
pd.set_option("display.max_columns", 20)


# %%
# Load sparse matrix + lookup tables
mat = load_npz(f"{in_dir}/{csr_npz}").tocsr()  # shape: (n_samples x n_sites)
pos = pd.read_parquet(
    f"{in_dir}/{pos_parquet}"
)  # columns: chromosome, position, position_id
samples = pd.read_parquet(f"{in_dir}/{samples_parquet}")  # columns: sample, row_id

# Safety alignments (position_id should be 0..n_cols-1 in order)
pos = pos.sort_values("position_id").reset_index(drop=True)
assert (pos["position_id"].to_numpy() == np.arange(mat.shape[1])).all()
samples = samples.sort_values("row_id").reset_index(drop=True)
assert (samples["row_id"].to_numpy() == np.arange(mat.shape[0])).all()

samples.head(), pos.head(), mat.shape

# %%
# Basic counts & sparsity
n_samples_tot, n_sites = mat.shape
nnz = mat.nnz
sparsity = 1 - nnz / (n_samples_tot * n_sites + 1e-9)
pd.DataFrame(
    [
        {
            "n_samples": n_samples_tot,
            "n_sites": n_sites,
            "n_observations": nnz,
            "sparsity": sparsity,
        }
    ]
)

# %%
# Per-sample summaries (fast via sparse ops)
row_counts = mat.getnnz(axis=1).astype(np.int32)  # non-missing per sample
row_sums = np.array(mat.sum(axis=1)).ravel().astype(np.float32)
row_means = np.divide(
    row_sums, row_counts, out=np.full_like(row_sums, np.nan), where=row_counts > 0
)

per_sample = (
    pd.DataFrame(
        {
            "sample": samples["sample"].to_numpy(),
            "n_nonmissing": row_counts,
            "mean_meth": row_means,
        }
    )
    .sort_values("n_nonmissing", ascending=False)
    .reset_index(drop=True)
)

per_sample

# %%
# Per-site coverage distribution
site_cov = mat.getnnz(axis=0).astype(np.int32)  # length = n_sites
pd.Series(site_cov).describe(percentiles=[0.5, 0.9, 0.99]).to_frame(name="site_cov").T

# %%
# Histogram of all methylation values (uses only observed entries)
plt.figure(figsize=(6, 4))
plt.hist(mat.data, bins=60)
plt.title("Methylation distribution (all observations)")
plt.xlabel("methylation")
plt.ylabel("count")
plt.tight_layout()
plt.show()

# %%
# Observations by chromosome (aggregate nnz per site by chromosome)
# site_cov is nnz per col; join to pos to summarize by 'chromosome'
tmp = pd.DataFrame({"position_id": np.arange(n_sites), "n_obs": site_cov})
tmp = tmp.merge(pos[["position_id", "chromosome"]], on="position_id", how="left")
chr_counts = (
    tmp.groupby("chromosome", observed=True)["n_obs"]
    .sum()
    .sort_values(ascending=False)
    .rename("n_obs")
    .reset_index()
)

plt.figure(figsize=(8, 4))
plt.bar(chr_counts["chromosome"], chr_counts["n_obs"])
plt.title("Observations by chromosome")
plt.xticks(rotation=90)
plt.ylabel("n_obs")
plt.tight_layout()
plt.show()
chr_counts.head(10)

# %%
# ECDF of site coverage (#samples covering site)
xs = np.sort(site_cov)
ys = np.arange(1, xs.size + 1) / xs.size
plt.figure(figsize=(6, 4))
plt.plot(xs, ys)
plt.title("ECDF: #samples covering each CpG")
plt.xlabel("#samples")
plt.ylabel("ECDF")
plt.tight_layout()
plt.show()

# %%
# Build a dense block (random subset) for correlation/PCA
n_positions_eff = min(n_positions, n_sites)
n_samples_eff = min(n_samples, n_samples_tot)

sel_cols = rng.choice(n_sites, size=n_positions_eff, replace=False)
sel_rows = rng.choice(n_samples_tot, size=n_samples_eff, replace=False)

block_sparse = mat[sel_rows[:, None], sel_cols]  # still sparse
block = block_sparse.toarray().astype("float32")  # densify small block

block_df = pd.DataFrame(
    block,
    index=samples.loc[sel_rows, "sample"].to_list(),
    columns=pos.loc[sel_cols, "position_id"].to_list(),
)

block_df.shape, np.mean(np.isnan(block_df.to_numpy()))

# %%
# Dense block quick looks
plt.figure(figsize=(6, 4))
bvals = block_df.to_numpy().ravel()
bvals = bvals[np.isfinite(bvals)]
plt.hist(bvals, bins=60)
plt.title("Dense block methylation")
plt.xlabel("methylation")
plt.ylabel("count")
plt.tight_layout()
plt.show()

block_mean = block_df.mean(axis=1, skipna=True).rename("mean_methylation")
block_cov = block_df.notna().sum(axis=1).rename("covered_sites")
pd.concat([block_mean, block_cov], axis=1).sort_values(
    "covered_sites", ascending=False
).head(10)

# %%
# Sample–sample correlation on dense block
corr = block_df.T.corr(method="pearson", min_periods=100).astype("float32")
plt.figure(figsize=(6, 4))
plt.hist(corr.stack().to_numpy(), bins=60)
plt.title("Sample–sample correlation (dense block)")
plt.xlabel("r")
plt.ylabel("count")
plt.tight_layout()
plt.show()
corr.iloc[:5, :5]

# %%
# PCA / SVD
# Option A: PCA on dense block (fills NaNs with column means)
try:
    from sklearn.decomposition import PCA

    X = block_df.fillna(block_df.mean()).to_numpy(np.float32)
    pca = PCA(n_components=2, random_state=seed)
    Z = pca.fit_transform(X)
    plt.figure(figsize=(5, 5))
    plt.scatter(Z[:, 0], Z[:, 1], s=12)
    plt.title("PCA (dense block)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("PCA skipped:", e)

# %%
# Option B: TruncatedSVD directly on the FULL sparse matrix (no densification)
try:
    from sklearn.decomposition import TruncatedSVD

    svd = TruncatedSVD(n_components=2, random_state=seed)
    XS = svd.fit_transform(mat)  # shape: (n_samples, 2)

    plt.figure(figsize=(6, 6))
    plt.scatter(XS[:, 0], XS[:, 1], s=12)

    # add labels for each sample
    for i, name in enumerate(samples["sample"]):
        plt.text(XS[i, 0], XS[i, 1], str(name), fontsize=8, ha="center", va="center")

    plt.title("Sparse SVD (all data)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("Sparse SVD skipped:", e)


# %%
# Save key artifacts
per_sample.to_parquet(f"{out_dir}/per_sample_summary.parquet", index=False)
pd.Series(site_cov, name="n_samples_covering").to_parquet(
    f"{out_dir}/site_coverage.parquet"
)
chr_counts.to_parquet(f"{out_dir}/per_chromosome_observations.parquet", index=False)
block_df.to_parquet(f"{out_dir}/dense_block.parquet")
corr.to_parquet(f"{out_dir}/sample_correlation.parquet")
pd.DataFrame(
    [
        {
            "n_samples": n_samples_tot,
            "n_sites": n_sites,
            "n_observations": nnz,
            "sparsity": sparsity,
        }
    ]
).to_csv(f"{out_dir}/summary_counts.csv", index=False)

# %% utils
from pathlib import Path
import matplotlib.pyplot as plt


def savefig(name):
    p = Path(out_dir) / "figs" / name
    plt.tight_layout()
    plt.savefig(p, dpi=150)
    plt.show()
# %% histogram of all methylation values
plt.figure(figsize=(6, 4))
plt.hist(mat.data, bins=60)
plt.title("Methylation distribution (all observations)")
plt.xlabel("methylation")
plt.ylabel("count")
savefig("hist_all_methylation.png")
# %% top samples bar
top_k = min(40, len(per_sample))
plt.figure(figsize=(9, 4))
plt.bar(per_sample["sample"].head(top_k), per_sample["n_nonmissing"].head(top_k))
plt.title(f"Top {top_k} samples by non-missing CpGs")
plt.xticks(rotation=90)
plt.ylabel("n_nonmissing")
savefig("bar_top_samples_nonmissing.png")
# %% observations by chromosome
plt.figure(figsize=(8, 4))
plt.bar(chr_counts["chromosome"], chr_counts["n_obs"])
plt.title("Observations by chromosome")
plt.xticks(rotation=90)
plt.ylabel("n_obs")
savefig("bar_obs_by_chr.png")
# %% ECDF of site coverage
xs = np.sort(site_cov)
ys = np.arange(1, xs.size + 1) / xs.size
plt.figure(figsize=(6, 4))
plt.plot(xs, ys)
plt.title("ECDF: #samples covering each CpG")
plt.xlabel("#samples")
plt.ylabel("ECDF")
savefig("ecdf_site_coverage.png")
# %% dense block histogram
plt.figure(figsize=(6, 4))
bvals = block_df.to_numpy().ravel()
bvals = bvals[np.isfinite(bvals)]
plt.hist(bvals, bins=60)
plt.title("Dense block methylation")
plt.xlabel("methylation")
plt.ylabel("count")
savefig("hist_dense_block.png")
# %% sample–sample correlation histogram
plt.figure(figsize=(6, 4))
plt.hist(corr.stack().to_numpy(), bins=60)
plt.title("Sample–sample correlation (dense block)")
plt.xlabel("r")
plt.ylabel("count")
savefig("hist_sample_corr.png")
# %% Sparse SVD (all data) scatter with labels
try:
    from sklearn.decomposition import TruncatedSVD

    svd = TruncatedSVD(n_components=2, random_state=seed)
    XS = svd.fit_transform(mat)
    plt.figure(figsize=(6, 6))
    plt.scatter(XS[:, 0], XS[:, 1], s=12)
    for i, name in enumerate(samples["sample"]):
        plt.text(XS[i, 0], XS[i, 1], str(name), fontsize=8, ha="center", va="center")
    plt.title("Sparse SVD (all data)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    savefig("svd_sparse.png")
except Exception as e:
    print("Sparse SVD skipped:", e)
# %% save artifacts
per_sample.to_parquet(f"{out_dir}/per_sample_summary.parquet", index=False)

# site_cov: make it a DataFrame with position_id index for clarity
site_cov_df = pd.DataFrame(
    {
        "position_id": np.arange(mat.shape[1], dtype=np.int32),
        "n_samples_covering": site_cov.astype(np.int32),
    }
)
site_cov_df.to_parquet(f"{out_dir}/site_coverage.parquet", index=False)

chr_counts.to_parquet(f"{out_dir}/per_chromosome_observations.parquet", index=False)
block_df.to_parquet(f"{out_dir}/dense_block.parquet")
corr.to_parquet(f"{out_dir}/sample_correlation.parquet")

pd.DataFrame(
    [
        {
            "n_samples": mat.shape[0],
            "n_sites": mat.shape[1],
            "n_observations": int(mat.nnz),
            "sparsity": 1 - mat.nnz / (mat.shape[0] * mat.shape[1] + 1e-9),
        }
    ]
).to_csv(f"{out_dir}/summary_counts.csv", index=False)
