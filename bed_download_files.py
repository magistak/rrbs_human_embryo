import sys


if len(sys.argv) < 2:
    raise ValueError("GSE argument is required. Usage: python dowload_bed.py <GSE>")