"""Regenerate the bundled grayscale examples from the original NIST images."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

EXAMPLES = Path(__file__).resolve().parent / "examples"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EXAMPLES / "inputs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples = json.loads((EXAMPLES / "sources.json").read_text(encoding="utf-8"))

    for sample in samples:
        request = Request(sample["download_url"], headers={"User-Agent": "NIST-image-segmentation-sample/1.0"})
        with urlopen(request, timeout=45) as response:
            original = response.read()
        if hashlib.sha256(original).hexdigest() != sample["sha256"]:
            raise ValueError(f"Source checksum changed for {sample['source_file']}.")
        with Image.open(BytesIO(original)) as im:
            gray = im.convert("L").resize((720, 540), Image.Resampling.LANCZOS)
            output = args.out / sample["name"]
            gray.save(output)
            print(output)


if __name__ == "__main__":
    main()
