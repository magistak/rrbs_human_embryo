# %%
import pandas as pd
from pathlib import Path
from bs_cpg.download_ref import *
from bs_cpg.liftover_ps import *
import matplotlib.pyplot as plt
# %%
# load data
df = pd.read_parquet(path="data/smith/processed/cpgs_5_cov.parquet")
df
# %%
plt.hist(df["hESp1-E4"])

# %%
"hESp5-E4"
# %%
reads=cpg_reads(
    chromosomes = df["chromosome"],
    positions = df["pos"],
    ref_genome = "hg19",
    index_base = 0
)
reads
# %%
cpg_percent(reads)
# 100%
# %%
# smith data is 0 based and on hg19
# let's liftover to hg38, 0 based
%time
pos_lifted = liftover_positions(
    chromosomes= df["chromosome"],
    positions= df["pos"],
    genome_from= "hg19",
    genome_to= "hg38",
    index_base_from= 0,
    index_base_to= 0
)
pos_lifted

# %%
reads_lifted=cpg_reads(
    chromosomes = pos_lifted[0],
    positions = pos_lifted[1],
    ref_genome = "hg38",
    index_base = 0
)
reads_lifted

# %%
#cpg_percent(reads_lifted)
print(cpg_percent(reads_lifted))
reads_lifted.value_counts()

# %%
# create df_lifted b replaceing chromosome and pos
df_lifted = df.copy()
df_lifted["chromosome"] = pos_lifted[0]
df_lifted["pos"] = pos_lifted[1]
df_lifted["read"] = reads_lifted

# dropping where conversion didn't work
df_lifted = df_lifted.dropna(subset=["pos"])
df_lifted["pos"] = df_lifted["pos"].astype(int)
df_lifted

# %%
df_lifted.to_parquet("data/smith/processed/cpgs_5_cov_hg38_index0.parquet")



