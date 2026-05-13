# %%
import pandas as pd
from bs_cpg.download_ref import *
from bs_cpg.liftover_ps import *
from pathlib import Path
import multiprocessing as mp
from collections import defaultdict

# %%
def process_file(bed_file):
    cols = [0, 1, 3, 4, 5]
    names = [
        "chromosome",
        "position",
        "coverage",
        "methylation",
        "strand"]
    dtypes ={
        0:"category",
        1:"Int32",
        3:"string",
        4:"float32",
        5:"category"
    }

    df = pd.read_csv(
        bed_file,
        sep="\t",
        header=None,
        comment="#",
        compression="gzip",
        usecols=cols,
        dtype=dtypes
    )
    df.columns = names
    df["coverage"] = df["coverage"].str.split("/").str[1].astype("int32")
    df = df[df["coverage"] >= 5]

    # liftover
    pos_lifted = liftover_positions(
        chromosomes=df["chromosome"].astype(str),
        positions=df["position"],
        genome_from="hg19",
        genome_to="hg38",
        index_base_from=1,
        index_base_to=0,
    )

    df["chromosome"] = pos_lifted[0]
    df["position"] = pos_lifted[1]

    # Unite duplicates efficiently (only process duplicates)
    dup_mask = df.duplicated(subset=["chromosome", "position"], keep=False)
    df_unique = df[~dup_mask]
    df_dup = df[dup_mask]

    if not df_dup.empty:
        df_dup_grouped = df_dup.groupby(["chromosome", "position"], as_index=False).agg(
            methylation=(
                "methylation",
                lambda x: (x * df_dup.loc[x.index, "coverage"]).sum()
                / df_dup.loc[x.index, "coverage"].sum(),
            ),
            coverage=("coverage", "sum"),
            strand=("strand", "first"),
        )
        df = pd.concat([df_unique, df_dup_grouped], ignore_index=True)
    else:
        df = df_unique

    df["position"] = df["position"].astype("int32")
    df["methylation"] = df["methylation"] / 100

    sample_name = Path(bed_file).name.replace(".bed.gz", "")
    return sample_name, df[["chromosome", "position", "methylation"]]

# %%
dir_path = Path("data/morival/raw/")
bed_files = list(dir_path.glob("*_RRBS_5x.bed.gz"))

with mp.Pool(5) as pool:
    results = pool.map(process_file, bed_files)

# %% save
# %% save
# %% save
# %% save
from pathlib import Path
import numpy as np
import pandas as pd
import time, json, gc
from datetime import datetime

# Optional: memory reporting if psutil is available
try:
    import psutil

    def meminfo():
        p = psutil.Process()
        rss = p.memory_info().rss / 1e9
        return f"{rss:,.2f} GB RSS"

except Exception:

    def meminfo():
        return "psutil not available"


start = time.perf_counter()


def log(msg):
    elapsed = time.perf_counter() - start
    print(f"[{elapsed:8.2f}s] {msg}  ({meminfo()})", flush=True)


outdir = Path("data/morival/processed")
outdir.mkdir(parents=True, exist_ok=True)

log("Collating per-sample data…")
samples = [s for s, _ in results]
dfs = [df.assign(sample=s) for s, df in results]
all_df = pd.concat(
    dfs, ignore_index=True
)  # cols: chromosome, position, methylation, sample
log(f"all_df built: {len(all_df):,} rows")

# Stable CpG ID map (genomic-ish: lexicographic chr, then position). Change if you want natural chr order.
log("Building CpG position map…")
pos_df = (
    all_df[["chromosome", "position"]]
    .drop_duplicates()
    .sort_values(["chromosome", "position"], kind="mergesort")
    .reset_index(drop=True)
)
pos_df["position_id"] = pos_df.index.astype(np.int32)
n_cols = len(pos_df)
log(f"CpG map ready: {n_cols:,} unique sites")

# Unique sample index (first-seen order)
log("Building sample index…")
samples_df = pd.DataFrame({"sample": pd.Index(samples).unique()})
samples_df["row_id"] = np.arange(len(samples_df), dtype=np.int32)
n_rows = len(samples_df)
log(f"Samples: {n_rows:,}")

# Join IDs
log("Joining IDs…")
all_df = (
    all_df.merge(pos_df, on=["chromosome", "position"], how="left").merge(
        samples_df, on="sample", how="left"
    )
)[["row_id", "position_id", "methylation"]]

# Dtypes (tight)
all_df["row_id"] = all_df["row_id"].astype(np.int32)
all_df["position_id"] = all_df["position_id"].astype(np.int32)
all_df["methylation"] = all_df["methylation"].astype(np.float32)
log("ID join done")

# Sanity: ensure uniqueness of (row_id, position_id) — remove this assert if you're 100% sure
dup_pairs = all_df.duplicated(["row_id", "position_id"]).sum()
if dup_pairs:
    raise ValueError(
        f"Found {dup_pairs:,} duplicate (row_id, position_id) pairs; expected none."
    )

# Build sparse COO → CSR
log("Constructing sparse matrix (COO)…")
r = all_df["row_id"].to_numpy(np.int32, copy=False)
c = all_df["position_id"].to_numpy(np.int32, copy=False)
v = all_df["methylation"].to_numpy(np.float32, copy=False)
nnz = v.size
shape = (n_rows, n_cols)
density = nnz / (n_rows * n_cols) if n_rows and n_cols else 0.0
log(f"COO arrays prepared: nnz={nnz:,}, shape={shape}, density={density:.6%}")

del all_df
gc.collect()

from scipy.sparse import coo_matrix, save_npz

log("Converting COO → CSR…")
csr = coo_matrix((v, (r, c)), shape=shape, dtype=np.float32).tocsr()
log("CSR ready")

# Save CSR .npz (compressed)
csr_path = outdir / "methyl_matrix_5_cov_hg38_index0_csr.npz"
log(f"Saving CSR to {csr_path.name} …")
save_npz(csr_path, csr, compressed=True)
log("CSR saved")

# Save lookup tables
log("Saving lookup tables…")
pos_df[["chromosome", "position", "position_id"]].to_parquet(
    outdir / "cpg_pos_5_cov_hg38_index0.parquet", index=False
)
samples_df.to_parquet(outdir / "samples.parquet", index=False)
log("Lookup tables saved")

# Save tiny metadata json
meta = {
    "shape": {"rows": int(shape[0]), "cols": int(shape[1])},
    "nnz": int(nnz),
    "density": float(density),
    "dtype": "float32",
    "created_at": datetime.utcnow().isoformat() + "Z",
    "csr_file": csr_path.name,
    "pos_file": "cpg_pos_5_cov_hg38_index0.parquet",
    "samples_file": "samples.parquet",
}
with open(outdir / "methyl_matrix_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

log("All done ✅")
