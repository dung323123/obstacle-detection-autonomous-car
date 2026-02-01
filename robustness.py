# preprocessing/robustness.py
import io, json, random
import numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw

INPUT_ROOT = Path("outputs_resized")
SPLIT = "val"

IMG_DIR = INPUT_ROOT / SPLIT / "images"
ANN_PATH = INPUT_ROOT / SPLIT / "annotations" / "data.json"

OUT_ROOT = Path("outputs_robust") / SPLIT  # mỗi condition 1 folder con

SEED = 1337
random.seed(SEED)
np.random.seed(SEED)

def pil_to_np(img):
    return np.asarray(img).astype(np.float32) / 255.0

def np_to_pil(x):
    x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(x)

def add_gaussian_noise(img, std=0.05):
    x = pil_to_np(img)
    noise = np.random.normal(0, std, x.shape).astype(np.float32)
    return np_to_pil(x + noise)

def add_salt_pepper(img, amount=0.02):
    x = pil_to_np(img)
    h, w, c = x.shape
    num = int(amount * h * w)
    ys = np.random.randint(0, h, num)
    xs = np.random.randint(0, w, num)
    # half salt, half pepper
    half = num // 2
    x[ys[:half], xs[:half], :] = 1.0
    x[ys[half:], xs[half:], :] = 0.0
    return np_to_pil(x)

def add_blur(img, radius=3):
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def brightness(img, factor):
    return ImageEnhance.Brightness(img).enhance(factor)

def contrast(img, factor):
    return ImageEnhance.Contrast(img).enhance(factor)

def add_fog(img, opacity=0.4):
    # alpha-blend white haze with a vertical gradient
    w, h = img.size
    fog = Image.new("RGB", (w, h), (255, 255, 255))
    # gradient mask
    m = Image.new("L", (w, h))
    arr = np.linspace(int(255 * opacity), int(255 * opacity * 0.6), h).astype(np.uint8)
    grad = np.repeat(arr[:, None], w, axis=1)
    m = Image.fromarray(grad, mode="L")
    return Image.composite(fog, img, m)  # where mask is 255 -> fog

def add_rain(img, density=900, alpha=90, length=18, thickness=1):
    # overlay streak lines
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for _ in range(density):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        dx = random.randint(3, 7)
        dy = length
        draw.line((x, y, x + dx, y + dy), fill=(200, 200, 200, alpha), width=thickness)
    base = img.convert("RGBA")
    out = Image.alpha_composite(base, overlay)
    return out.convert("RGB")

def jpeg_compress(img, quality=30):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def apply_condition(img, cond):
    if cond == "clean":
        return img
    if cond == "gaussian_noise":
        return add_gaussian_noise(img, std=0.05)
    if cond == "salt_pepper":
        return add_salt_pepper(img, amount=0.02)
    if cond == "blur":
        return add_blur(img, radius=3)
    if cond == "brightness_down":
        return brightness(img, 0.7)   # -30%
    if cond == "brightness_up":
        return brightness(img, 1.3)   # +30%
    if cond == "contrast_low":
        return contrast(img, 0.7)
    if cond == "contrast_high":
        return contrast(img, 1.3)
    if cond == "fog":
        return add_fog(img, opacity=0.4)
    if cond == "rain":
        return add_rain(img)
    if cond == "jpeg":
        return jpeg_compress(img, quality=30)
    raise ValueError(cond)

def main():
    data = json.loads(ANN_PATH.read_text())

    conditions = [
        "clean",
        "gaussian_noise",
        "salt_pepper",
        "blur",
        "brightness_down",
        "brightness_up",
        "contrast_low",
        "contrast_high",
        "fog",
        "rain",
        "jpeg",
    ]

    for cond in conditions:
        out_img_dir = OUT_ROOT / cond / "images"
        out_ann_dir = OUT_ROOT / cond / "annotations"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_ann_dir.mkdir(parents=True, exist_ok=True)

        # annotations: bbox giữ nguyên (không biến hình học), chỉ đổi file_name theo condition
        out_data = []

        for rec in data:
            in_path = IMG_DIR / rec["file_name"]
            if not in_path.exists():
                continue

            img = Image.open(in_path).convert("RGB")
            img2 = apply_condition(img, cond)

            new_name = f"{Path(rec['file_name']).stem}_{cond}.jpg"
            img2.save(out_img_dir / new_name, quality=95)

            rec2 = dict(rec)
            rec2["file_name"] = new_name
            out_data.append(rec2)

        (out_ann_dir / "data.json").write_text(json.dumps(out_data, indent=2))
        print(f"[{cond}] DONE -> {out_img_dir} ({len(out_data)} images)")

if __name__ == "__main__":
    main()
