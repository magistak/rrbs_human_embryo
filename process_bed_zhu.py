# %%
import pandas as pd
import os, tarfile, urllib.request

# %% download and untar
url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE81nnn/GSE81233/suppl/GSE81233_RAW.tar"
dest_dir = "data/zhu/raw"
os.makedirs(dest_dir, exist_ok=True)

tar_path = os.path.join(dest_dir, "GSE81233_RAW.tar")
if not os.path.exists(tar_path):  # avoid redownloading
    urllib.request.urlretrieve(url, tar_path)

with tarfile.open(tar_path) as tar:
    tar.extractall(dest_dir)

os.remove(tar_path)
# %%
