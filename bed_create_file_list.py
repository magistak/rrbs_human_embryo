import ftplib, re
from pathlib import Path
import pandas as pd, numpy as np
from urllib.request import urlretrieve
import sys

FTP = "ftp.ncbi.nlm.nih.gov"
if len(sys.argv) < 2:
    raise ValueError("GSE argument is required. Usage: python dowload_bed.py <GSE>")
GSE = sys.argv[1]
DIR = f"/geo/series/{GSE[:5]}nnn/{GSE}/suppl/"
PAT = re.compile(r"RRBS_.*\.bed\.txt\.gz$")

with ftplib.FTP(FTP) as ftp:
    ftp.login()                 # anonymous
    ftp.cwd(DIR)
    rrbs_files = [f for f in ftp.nlst() if PAT.search(f)]

# create directory if it does not exist named after GSE in data/raw/
Path(f"data/raw/{GSE}").mkdir(parents=True, exist_ok=True)

# save rrbs_files to data/raw/<GSE>/rrbs_files.txt
with open(f"data/raw/{GSE}/rrbs_files.txt", "w") as f:
    for file in rrbs_files:
        f.write(file + "\n")

print(len(rrbs_files), "RRBS files on server")