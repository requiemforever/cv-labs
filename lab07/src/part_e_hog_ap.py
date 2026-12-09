import os
import re
import glob
import zipfile
import urllib.request
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

DATA_DIR = "data/pennfudan"
RESULTS_DIR = "results"
FIGURES_DIR = "figures"
NUM_IMAGES = 30
NMS_IOU_THRESH = 0.5
MATCH_IOU_THRESH = 0.5

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def box_iou(box_a, box_b):
    """IoU для двох рамок у форматі [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def nms(boxes, scores, iou_thresh=0.5):
    """Крок 13. Власна реалізація немаксимального придушення."""
    if len(boxes) == 0:
        return [], []
    order = np.argsort(scores)[::-1]
    keep_boxes, keep_scores = [], []

    while len(order) > 0:
        idx = order[0]
        cur_box = boxes[idx]
        keep_boxes.append(cur_box)
        keep_scores.append(float(scores[idx]))

        rest = []
        for j in order[1:]:
            if box_iou(cur_box, boxes[j]) <= iou_thresh:
                rest.append(j)
        order = np.array(rest, dtype=int)

    return keep_boxes, keep_scores


def compute_pr_and_ap(detections, gt_by_image, iou_thresh=0.5):
    """
    Кроки 14–16.
    detections: список словників {"image_id": str, "box": [x1,y1,x2,y2], "score": float}
    gt_by_image: словник {image_id: [[x1,y1,x2,y2], ...]}
    """
    n_gt = sum(len(boxes) for boxes in gt_by_image.values())
    assert n_gt > 0, "Кількість еталонних рамок дорівнює 0."

    # Обов'язкове сортування всіх виявлень за спаданням впевненості
    dets_sorted = sorted(detections, key=lambda d: d["score"], reverse=True)
    matched = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_by_image.items()}

    tp_cum = 0
    fp_cum = 0
    recalls = []
    precisions = []
    rows = []

    for det in dets_sorted:
        img_id = det["image_id"]
        gt_boxes = gt_by_image.get(img_id, [])
        best_iou = 0.0
        best_idx = -1

        for idx, gt_box in enumerate(gt_boxes):
            iou = box_iou(det["box"], gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_iou >= iou_thresh and best_idx >= 0 and not matched[img_id][best_idx]:
            tp_cum += 1
            matched[img_id][best_idx] = True
            decision = "TP"
        else:
            fp_cum += 1
            decision = "FP"

        rec = tp_cum / n_gt
        prec = tp_cum / (tp_cum + fp_cum)
        recalls.append(rec)
        precisions.append(prec)
        rows.append({
            "image_id": img_id,
            "score": det["score"],
            "best_iou": best_iou,
            "decision": decision,
            "TP": tp_cum,
            "FP": fp_cum,
            "recall": rec,
            "precision": prec,
        })

    recalls = np.array(recalls, dtype=float)
    precisions = np.array(precisions, dtype=float)

    # Монотонізація precision справа наліво
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    # Площа під монотонізованою кривою
    idx_change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx_change + 1] - mrec[idx_change]) * mpre[idx_change + 1]))

    return ap, recalls, precisions, mrec, mpre, pd.DataFrame(rows)


def verify_lecture8_example():
    """Контрольна перевірка на прикладі з лекції 8 (слайди 50–51, очікувано AP = 0.65)."""
    # 4 еталонні квадрати 100x100 у різних позиціях
    gt_boxes = {
        "lec8": [
            [0, 0, 100, 100],      # GT 0
            [200, 0, 300, 100],    # GT 1
            [400, 0, 500, 100],    # GT 2
            [600, 0, 700, 100],    # GT 3 (пропущений)
        ]
    }
    # 6 виявлень із тими самими статусами TP/FP і дублікатом на GT 1
    dets = [
        {"image_id": "lec8", "box": [0, 0, 90, 90], "score": 0.95},      # TP (GT 0, IoU=0.81)
        {"image_id": "lec8", "box": [200, 0, 280, 80], "score": 0.90},   # TP (GT 1, IoU=0.64)
        {"image_id": "lec8", "box": [400, 0, 460, 60], "score": 0.75},   # FP (низький IoU=0.36)
        {"image_id": "lec8", "box": [200, 0, 285, 85], "score": 0.60},   # FP (дублікат GT 1, IoU=0.72)
        {"image_id": "lec8", "box": [400, 0, 475, 75], "score": 0.45},   # TP (GT 2, IoU=0.56)
        {"image_id": "lec8", "box": [600, 0, 630, 30], "score": 0.20},   # FP (низький IoU=0.09)
    ]
    ap, _, _, _, _, df_check = compute_pr_and_ap(dets, gt_boxes, iou_thresh=0.5)
    print("Контрольна перевірка на прикладі з лекції 8:")
    print(df_check[["score", "best_iou", "decision", "TP", "FP", "recall", "precision"]].round(3).to_string(index=False))
    print(f"Отриманий AP = {ap:.4f} (очікувано 0.6500)")
    assert abs(ap - 0.65) < 1e-6, f"Помилка перевірки AP: отримано {ap}, очікувано 0.65"
    print("Перевірка пройдена успішно.\n")


def download_pennfudan_if_needed():
    root = os.path.join(DATA_DIR, "PennFudanPed")
    if os.path.isdir(root):
        return root
    zip_path = os.path.join(DATA_DIR, "PennFudanPed.zip")
    url = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
    print(f"Завантаження Penn-Fudan Pedestrian з {url} ...")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    os.remove(zip_path)
    print("Датасет розпаковано.\n")
    return root


def parse_pennfudan_annotation(txt_path):
    boxes = []
    pattern = re.compile(r"\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)")
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "Bounding box for object" in line:
                m = pattern.search(line)
                if m:
                    x1, y1, x2, y2 = map(int, m.groups())
                    boxes.append([x1, y1, x2, y2])
    return boxes


# --- 1. КОНТРОЛЬНА ПЕРЕВІРКА (ЛЕКЦІЯ 8) ---
verify_lecture8_example()

# --- 2. ЗАВАНТАЖЕННЯ ДАНИХ І ЗАПУСК HOG + NMS ---
dataset_root = download_pennfudan_if_needed()
img_paths = sorted(glob.glob(os.path.join(dataset_root, "PNGImages", "*.png")))[:NUM_IMAGES]
assert len(img_paths) == NUM_IMAGES, f"Знайдено лише {len(img_paths)} зображень."

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

all_detections = []
gt_by_image = {}
total_raw_dets = 0
sample_vis = []

for idx, img_path in enumerate(img_paths):
    img_id = os.path.splitext(os.path.basename(img_path))[0]
    ann_path = os.path.join(dataset_root, "Annotation", f"{img_id}.txt")
    gt_boxes = parse_pennfudan_annotation(ann_path)
    gt_by_image[img_id] = gt_boxes

    img = cv2.imread(img_path)
    rects, weights = hog.detectMultiScale(
        img,
        winStride=(8, 8),
        padding=(4, 4),
        scale=1.05,
    )

    raw_boxes = [[int(x), int(y), int(x + w), int(y + h)] for (x, y, w, h) in rects]
    raw_scores = weights.flatten().tolist() if len(weights) > 0 else []
    total_raw_dets += len(raw_boxes)

    # Крок 13: NMS
    kept_boxes, kept_scores = nms(raw_boxes, raw_scores, iou_thresh=NMS_IOU_THRESH)

    for b, s in zip(kept_boxes, kept_scores):
        all_detections.append({"image_id": img_id, "box": b, "score": s})

    if idx < 3:
        vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for gx1, gy1, gx2, gy2 in gt_boxes:
            cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 220, 0), 2)
        for (x1, y1, x2, y2), sc in zip(kept_boxes, kept_scores):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 50, 50), 2)
            cv2.putText(vis, f"{sc:.2f}", (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 50, 50), 1)
        sample_vis.append((img_id, vis))

# --- 3. ОБЧИСЛЕННЯ PR-КРИВОЇ ТА AP ---
ap, recalls, precisions, mrec, mpre, df_pr = compute_pr_and_ap(
    all_detections, gt_by_image, iou_thresh=MATCH_IOU_THRESH
)

n_gt_total = sum(len(v) for v in gt_by_image.values())
tp_total = int((df_pr["decision"] == "TP").sum()) if len(df_pr) > 0 else 0
fp_total = int((df_pr["decision"] == "FP").sum()) if len(df_pr) > 0 else 0
fn_total = n_gt_total - tp_total

print(f"Датасет: Penn-Fudan Pedestrian (перші {NUM_IMAGES} кадрів)")
print(f"Усього еталонних об'єктів (GT): {n_gt_total}")
print(f"Виявлень до NMS: {total_raw_dets}, після NMS (IoU <= {NMS_IOU_THRESH}): {len(all_detections)}")
print(f"TP = {tp_total}, FP = {fp_total}, FN = {fn_total}")
print(f"Максимальний Recall = {recalls.max():.4f}" if len(recalls) > 0 else "Виявлень немає")
print(f"AP@0.5 = {ap:.4f}")

df_pr.to_csv(os.path.join(RESULTS_DIR, "hog_pr_curve.csv"), index=False)

# --- 4. ГРАФІК PR-КРИВОЇ ---
plt.figure(figsize=(7, 5))
plt.plot(recalls, precisions, color="steelblue", linewidth=1.5, alpha=0.7, label="Сира PR-крива")
plt.step(mrec, mpre, where="pre", color="darkred", linewidth=2.0, label=f"Монотонізована PR-крива (AP = {ap:.4f})")
plt.fill_between(mrec, mpre, step="pre", alpha=0.15, color="darkred")
plt.xlabel("Recall (Повнота)")
plt.ylabel("Precision (Точність)")
plt.title(f"Крива Precision–Recall для HOG+SVM (Penn-Fudan, {NUM_IMAGES} кадрів, IoU ≥ 0.5)")
plt.xlim(0.0, 1.02)
plt.ylim(0.0, 1.05)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "pr_curve_hog.png"), dpi=300, bbox_inches="tight")
plt.close()

# --- 5. ВІЗУАЛІЗАЦІЯ ПРИКЛАДІВ ДЕТЕКТУВАННЯ ---
fig, axes = plt.subplots(1, len(sample_vis), figsize=(14, 4.5))
for ax, (img_id, vis) in zip(axes, sample_vis):
    ax.imshow(vis)
    ax.set_title(f"{img_id} (зелений — GT, червоний — HOG)", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "hog_detections_sample.png"), dpi=300, bbox_inches="tight")
plt.close()

print("\nЗбережено: figures/pr_curve_hog.png, figures/hog_detections_sample.png, results/hog_pr_curve.csv")
