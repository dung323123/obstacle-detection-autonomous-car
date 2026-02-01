# preprocessing/pseudomask.py
import json
import numpy as np
from pathlib import Path
from PIL import Image

# input từ outputs_resized để đúng paper (1280x768)
INPUT_ROOT = Path("outputs_resized")
OUTPUT_ROOT = Path("outputs_resized")  # lưu chung, tạo thêm folder masks/
SPLITS = ("train", "val")

# category_id theo script của bạn: vehicle=1, pedestrian=2, cyclist=3, background=0
BACKGROUND = 0

def main():
    for split in SPLITS:
        img_dir = INPUT_ROOT / split / "images"
        ann_path = INPUT_ROOT / split / "annotations" / "data.json"
        out_mask_dir = OUTPUT_ROOT / split / "masks"
        out_mask_dir.mkdir(parents=True, exist_ok=True)

        data = json.loads(ann_path.read_text())

        for rec in data:
            w, h = rec["width"], rec["height"]
            mask = np.full((h, w), BACKGROUND, dtype=np.uint8)

            # paper: fill bounding box with class label (coarse)
            # xử lý overlap: ưu tiên bbox lớn hơn trước (giảm “đè” bởi bbox nhỏ)
            anns = rec.get("annotations", [])
            anns_sorted = sorted(anns, key=lambda a: a["bbox"][2] * a["bbox"][3], reverse=True)

            for ann in anns_sorted:
                cid = int(ann["category_id"])
                x, y, bw, bh = ann["bbox"]

                x1 = int(max(0, np.floor(x)))
                y1 = int(max(0, np.floor(y)))
                x2 = int(min(w, np.ceil(x + bw)))
                y2 = int(min(h, np.ceil(y + bh)))

                if x2 <= x1 or y2 <= y1:
                    continue
                mask[y1:y2, x1:x2] = cid

            # save PNG mask (single-channel)
            mask_name = Path(rec["file_name"]).with_suffix(".png").name
            Image.fromarray(mask, mode="L").save(out_mask_dir / mask_name)

        print(f"[{split}] DONE masks -> {out_mask_dir}")

if __name__ == "__main__":
    main()
