# preprocessing/resize_crop.py
import json
from pathlib import Path
from PIL import Image

TARGET_W = 1280
TARGET_H = 768

INPUT_ROOT = Path("outputs")
OUTPUT_ROOT = Path("outputs_resized")  # Not overwrite outputs/
SPLITS = ("train", "val")

def resize_and_center_crop(img: Image.Image, target_w: int, target_h: int):
    """
    Preserve aspect ratio: scale up/down so that BOTH target dims are covered,
    then center crop to (target_w, target_h).
    Returns: (img_out, scale, crop_left, crop_top, scaled_w, scaled_h)
    """
    w, h = img.size
    scale = max(target_w / w, target_h / h)
    sw, sh = int(round(w * scale)), int(round(h * scale))
    img_resized = img.resize((sw, sh), resample=Image.BILINEAR)

    left = (sw - target_w) // 2
    top  = (sh - target_h) // 2
    img_cropped = img_resized.crop((left, top, left + target_w, top + target_h))
    return img_cropped, scale, left, top, sw, sh

def transform_bbox_xywh(bbox, scale, crop_left, crop_top):
    """
    bbox: [x, y, w, h] in original image coords.
    Apply scale, then subtract crop offset (center crop on scaled image).
    """
    x, y, w, h = bbox
    x2 = x + w
    y2 = y + h

    # scale
    x *= scale; y *= scale; x2 *= scale; y2 *= scale

    # crop shift
    x -= crop_left; x2 -= crop_left
    y -= crop_top;  y2 -= crop_top

    # clip to target frame
    x_cl = max(0.0, min(TARGET_W, x))
    y_cl = max(0.0, min(TARGET_H, y))
    x2_cl = max(0.0, min(TARGET_W, x2))
    y2_cl = max(0.0, min(TARGET_H, y2))

    nw = x2_cl - x_cl
    nh = y2_cl - y_cl
    return [float(x_cl), float(y_cl), float(nw), float(nh)]

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        in_img_dir = INPUT_ROOT / split / "images"
        in_ann_path = INPUT_ROOT / split / "annotations" / "data.json"

        out_img_dir = OUTPUT_ROOT / split / "images"
        out_ann_dir = OUTPUT_ROOT / split / "annotations"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_ann_dir.mkdir(parents=True, exist_ok=True)

        data = json.loads(in_ann_path.read_text())

        new_data = []
        for rec in data:
            in_path = in_img_dir / rec["file_name"]
            if not in_path.exists():
                continue

            img = Image.open(in_path).convert("RGB")
            out_img, scale, crop_left, crop_top, sw, sh = resize_and_center_crop(
                img, TARGET_W, TARGET_H
            )

            # save image
            out_path = out_img_dir / rec["file_name"]
            out_img.save(out_path, quality=95)

            # update bboxes
            anns_new = []
            for ann in rec.get("annotations", []):
                bbox_new = transform_bbox_xywh(ann["bbox"], scale, crop_left, crop_top)

                # drop degenerate / fully cropped-out boxes
                if bbox_new[2] <= 1.0 or bbox_new[3] <= 1.0:
                    continue

                ann2 = dict(ann)
                ann2["bbox"] = bbox_new
                anns_new.append(ann2)

            rec2 = dict(rec)
            rec2["width"] = TARGET_W
            rec2["height"] = TARGET_H
            rec2["annotations"] = anns_new
            new_data.append(rec2)

        (out_ann_dir / "data.json").write_text(json.dumps(new_data, indent=2))
        print(f"[{split}] DONE. images={len(new_data)} -> {out_img_dir}")

# preprocessing/resize_crop.py
import os, json
from pathlib import Path
from PIL import Image

TARGET_W = 1280
TARGET_H = 768

INPUT_ROOT = Path("outputs")
OUTPUT_ROOT = Path("outputs_resized")  
SPLITS = ("train", "val")

def resize_and_center_crop(img: Image.Image, target_w: int, target_h: int):
    """
    Preserve aspect ratio: scale up/down so that BOTH target dims are covered,
    then center crop to (target_w, target_h).
    Returns: (img_out, scale, crop_left, crop_top, scaled_w, scaled_h)
    """
    w, h = img.size
    scale = max(target_w / w, target_h / h)
    sw, sh = int(round(w * scale)), int(round(h * scale))
    img_resized = img.resize((sw, sh), resample=Image.BILINEAR)

    left = (sw - target_w) // 2
    top  = (sh - target_h) // 2
    img_cropped = img_resized.crop((left, top, left + target_w, top + target_h))
    return img_cropped, scale, left, top, sw, sh

def transform_bbox_xywh(bbox, scale, crop_left, crop_top):
    """
    bbox: [x, y, w, h] in original image coords.
    Apply scale, then subtract crop offset (center crop on scaled image).
    """
    x, y, w, h = bbox
    x2 = x + w
    y2 = y + h

    # scale
    x *= scale; y *= scale; x2 *= scale; y2 *= scale

    # crop shift
    x -= crop_left; x2 -= crop_left
    y -= crop_top;  y2 -= crop_top

    # clip to target frame
    x_cl = max(0.0, min(TARGET_W, x))
    y_cl = max(0.0, min(TARGET_H, y))
    x2_cl = max(0.0, min(TARGET_W, x2))
    y2_cl = max(0.0, min(TARGET_H, y2))

    nw = x2_cl - x_cl
    nh = y2_cl - y_cl
    return [float(x_cl), float(y_cl), float(nw), float(nh)]

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        in_img_dir = INPUT_ROOT / split / "images"
        in_ann_path = INPUT_ROOT / split / "annotations" / "data.json"

        out_img_dir = OUTPUT_ROOT / split / "images"
        out_ann_dir = OUTPUT_ROOT / split / "annotations"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_ann_dir.mkdir(parents=True, exist_ok=True)

        data = json.loads(in_ann_path.read_text())

        new_data = []
        for rec in data:
            in_path = in_img_dir / rec["file_name"]
            if not in_path.exists():
                continue

            img = Image.open(in_path).convert("RGB")
            out_img, scale, crop_left, crop_top, sw, sh = resize_and_center_crop(
                img, TARGET_W, TARGET_H
            )

            # save image
            out_path = out_img_dir / rec["file_name"]
            out_img.save(out_path, quality=95)

            # update bboxes
            anns_new = []
            for ann in rec.get("annotations", []):
                bbox_new = transform_bbox_xywh(ann["bbox"], scale, crop_left, crop_top)

                # drop degenerate / fully cropped-out boxes
                if bbox_new[2] <= 1.0 or bbox_new[3] <= 1.0:
                    continue

                ann2 = dict(ann)
                ann2["bbox"] = bbox_new
                anns_new.append(ann2)

            rec2 = dict(rec)
            rec2["width"] = TARGET_W
            rec2["height"] = TARGET_H
            rec2["annotations"] = anns_new
            new_data.append(rec2)

        (out_ann_dir / "data.json").write_text(json.dumps(new_data, indent=2))
        print(f"[{split}] DONE. images={len(new_data)} - {out_img_dir}")

if __name__ == "__main__":
    main()
