import os
import shutil
import sys
import urllib.request

import py7zr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "data", "raw")
BASE = "https://www.aitex.es/wp-content/uploads/2019/07/"
ARCHIVES = ["Defect_images.7z", "NODefect_images.7z", "Mask_images.7z"]
# aitex.es returns 403 for Python's default "Python-urllib" User-Agent.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)


def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest + ".part"
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    os.replace(tmp, dest)  # only keep the archive once it is complete


def main():
    os.makedirs(DEST, exist_ok=True)
    for name in ARCHIVES:
        folder = os.path.join(DEST, name.replace(".7z", ""))
        if os.path.isdir(folder) and os.listdir(folder):
            print(f"{folder} already present, skipping")
            continue
        archive = os.path.join(DEST, name)
        if not os.path.exists(archive):
            print(f"downloading {BASE + name} ...")
            download(BASE + name, archive)
        print(f"extracting {name} ...")
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(DEST)
    print("done:", DEST)


if __name__ == "__main__":
    sys.exit(main())
