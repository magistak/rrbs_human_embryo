# %%
import pandas as pd
import os, tarfile, urllib.request
from bs_cpg.download_ref import *
from bs_cpg.liftover_ps import *

# %% download and untar
url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164365/suppl/GSE164365_RAW.tar"
dest_dir = "data/morival/raw"
os.makedirs(dest_dir, exist_ok=True)

tar_path = os.path.join(dest_dir, "GSE164365_RAW.tar")
if not os.path.exists(tar_path):  # avoid redownloading
    urllib.request.urlretrieve(url, tar_path)

with tarfile.open(tar_path) as tar:
    tar.extractall(dest_dir)

os.remove(tar_path)
# %%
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
    "data/morival/raw/GSM5008484_iPSC_C1_RRBS_5x.bed.gz",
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
df

# %% processing
df_neg=df[df["strand"] == "-"][:1000]
df_pos = df[df["strand"] == "+"][:1000]

# %%
reads=cpg_reads(
    chromosomes = df_pos["chromosome"],
    positions = df_pos["position"],
    ref_genome = "hg19",
    index_base = 1
)
cpg_percent(reads)
# positive reads are indexed base 1
# %%
reads = cpg_reads(
    chromosomes=df_neg["chromosome"],
    positions=df_neg["position"],
    ref_genome="hg19",
    index_base=1,
)
cpg_percent(reads)
# negative reads are indexed base 1 as well

# %% liftover
pos_lifted = liftover_positions(
    chromosomes=df["chromosome"].astype(str),
    positions=df["position"],
    genome_from="hg19",
    genome_to="hg38",
    index_base_from=1,
    index_base_to=0,
)
pos_lifted

# %%
reads2 = cpg_reads(
    chromosomes=pos_lifted[0],
    positions=pos_lifted[1],
    ref_genome="hg38",
    index_base=0,
)
cpg_percent(reads2)
# %%
from collections import Counter

Counter(pos_lifted[0])

# %%
df["chromosome"] = pos_lifted[0]
df["position"] = pos_lifted[1]
df.dropna(inplace=True)
df
# %%
df[["chromosome", "position", "methylation"]]
# %%
df.duplicated(subset=["chromosome", "position"]).any()
