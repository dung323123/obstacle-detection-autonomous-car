import os, io, json
import tensorflow as tf
from waymo_open_dataset import dataset_pb2 as open_dataset
from waymo_open_dataset import label_pb2
from PIL import Image
from tqdm import tqdm

# ------------- config --------------------

USE_CAMERA = open_dataset.CameraName.FRONT

FRAME_STRIDE = 5   # takes 1 of each 5 frames

CLASSES = {
    label_pb2.Label.TYPE_VEHICLE: 1,
    label_pb2.Label.TYPE_PEDESTRIAN: 2,
    label_pb2.Label.TYPE_CYCLIST: 3,
}

folders = ("train", "val")

for folder in folders:

    SPLIT_FILE = "splits/" + folder + ".txt"
    OUT_DIR = "outputs/" + folder

    os.makedirs(f"{OUT_DIR}/images", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/annotations", exist_ok=True)

    data = []
    img_id = 0
    ann_id = 0

    def save_image(jpeg_bytes, path):
        img = Image.open(io.BytesIO(jpeg_bytes))
        img.save(path)
        return img.size

    with open(SPLIT_FILE) as f:
        tfrecords = [l.strip() for l in f if l.strip()]

    for tfrecord in tfrecords:
        dataset = tf.data.TFRecordDataset(tfrecord)

        frame_idx = 0   # reset for each segment

        for raw in tqdm(dataset, desc=os.path.basename(tfrecord)):
            # ---- temporal subsampling ----
            if frame_idx % FRAME_STRIDE != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            frame = open_dataset.Frame()
            frame.ParseFromString(raw.numpy())

            # ---- FRONT camera image ----
            img_msg = next((im for im in frame.images if im.name == USE_CAMERA), None)
            if img_msg is None:
                continue

            img_name = f"{img_id:06d}.jpg"
            img_path = f"{OUT_DIR}/images/{img_name}"
            w, h = save_image(img_msg.image, img_path)

            record = {
                "image_id": img_id,
                "file_name": img_name,
                "width": w,
                "height": h,
                "annotations": []
            }

            # ---- 2D camera labels ----
            for cl in frame.camera_labels:
                if cl.name != USE_CAMERA:
                    continue
                for lab in cl.labels:
                    if lab.type not in CLASSES:
                        continue
                    b = lab.box
                    record["annotations"].append({
                        "id": ann_id,
                        "category_id": CLASSES[lab.type],
                        "bbox": [
                            b.center_x - b.length / 2,
                            b.center_y - b.width / 2,
                            b.length,
                            b.width
                        ]
                    })
                    ann_id += 1

            data.append(record)
            img_id += 1

    with open(f"{OUT_DIR}/annotations/data.json", "w") as f:
        json.dump(data, f, indent=2)

    print("DONE — total images:", img_id)
