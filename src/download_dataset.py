"""Download NSL-KDD (KDDTrain+.txt and KDDTest+.txt) into data/."""

import sys
import urllib.request

from src.config import DATA_DIR, TEST_FILE, TRAIN_FILE

# Public GitHub mirror of the official NSL-KDD text files
MIRROR_URLS = {
    TRAIN_FILE: "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    TEST_FILE: "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}


def download_all() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for dest, url in MIRROR_URLS.items():
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
            continue
        print(f"Downloading {dest.name} ...")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"  [OK] Saved {dest.name} ({dest.stat().st_size:,} bytes)")
        except Exception as exc:
            print(f"  [ERROR] Could not download {dest.name}: {exc}", file=sys.stderr)
            print(f"  URL tried: {url}", file=sys.stderr)
            print("  Tip: Download manually from Kaggle or https://www.unb.ca/cic/datasets/nsl.html", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    download_all()
