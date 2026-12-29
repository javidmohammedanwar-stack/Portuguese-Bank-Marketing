"""Download only the verified official UCI dataset; no raw data is tracked."""
from pathlib import Path
import argparse
import hashlib
import io
from urllib.request import urlopen
from zipfile import ZipFile
from .benchmark import SHA256, ROOT

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
ARCHIVE_SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"

def extract(archive: bytes) -> bytes:
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Upstream archive differs from verified snapshot. Review before updating pins.")
    with ZipFile(io.BytesIO(archive)) as outer:
        with ZipFile(io.BytesIO(outer.read("bank-additional.zip"))) as inner:
            csv = inner.read("bank-additional/bank-additional-full.csv")
    if hashlib.sha256(csv).hexdigest() != SHA256:
        raise ValueError("CSV checksum mismatch.")
    return csv

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,help="Use a manually downloaded official ZIP instead of network access.")
    ap.add_argument("--output",type=Path,default=ROOT/"data"/"bank-additional-full.csv")
    args=ap.parse_args()
    if args.archive:
        raw=args.archive.read_bytes()
    else:
        with urlopen(URL,timeout=30) as r:
            raw=r.read(2_000_001)
        if len(raw)>2_000_000:
            raise ValueError("Unexpected archive size.")
    csv=extract(raw)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists() and args.output.read_bytes()!=csv:
        raise FileExistsError("Refusing to replace a different existing dataset.")
    args.output.write_bytes(csv)
    print(f"Verified UCI CSV: {args.output} (SHA-256 {SHA256})")

if __name__=="__main__":
    main()
