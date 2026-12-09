import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max

np.random.seed(42)

# Стандартні діаметри монет євро (мм, специфікація ЄЦБ)
COIN_DIAMETERS_MM = {
    "1c": 16.25,
    "2c": 18.75,
    "5c": 21.25,
    "10c": 19.75,
    "20c": 22.25,
    "50c": 24.25,
    "1e": 23.25,
    "2e": 25.75,
}

A4_W_MM = 210.0
A4_H_MM = 297.0
PX_PER_MM = 5.0  # 1050 x 1485 px після випрямлення
BORDER_MARGIN_MM = 6.0

IMG_DIR = "data/images"
GT_CSV = "data/ground_truth.csv"
RESULTS_DIR = "results"
FIGURES_DIR = "figures"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def order_corners(pts):
    """Впорядковує 4 кути: [top-left, top-right, bottom-right, bottom-left]."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)],
    ], dtype=np.float32)


def detect_a4_quad(img_bgr):
    """
    Пошук 4 кутів білого аркуша А4 на темнішому столі.
    Повертає (quad_4x2, a4_mask) або (None, None), якщо аркуш не знайдено.
    """
    h, w = img_bgr.shape[:2]
    scale = min(1200.0 / max(h, w), 1.0)
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Білий папір: висока яскравість V і низька насиченість S
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th_v = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low_s = (hsv[:, :, 1] < 65).astype(np.uint8) * 255
    paper_mask = cv2.bitwise_and(th_v, low_s)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(paper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / (small.shape[0] * small.shape[1])
    if area_ratio < 0.15 or area_ratio > 0.96:
        return None, None

    # Апроксимація чотирикутником (через опуклу оболонку для стійкості до монет біля краю)
    hull = cv2.convexHull(largest)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in [0.02, 0.03, 0.04, 0.05]:
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx
            break

    if quad is None:
        return None, None

    pts = order_corners(quad) / scale
    # Перевірка співвідношення сторін (А4 ~ 1.414, допуск [1.15, 1.70] через перспективу)
    w_top = np.linalg.norm(pts[1] - pts[0])
    w_bot = np.linalg.norm(pts[2] - pts[3])
    h_left = np.linalg.norm(pts[3] - pts[0])
    h_right = np.linalg.norm(pts[2] - pts[1])
    avg_w = 0.5 * (w_top + w_bot)
    avg_h = 0.5 * (h_left + h_right)
    aspect = max(avg_w, avg_h) / max(min(avg_w, avg_h), 1.0)
    if not (1.15 <= aspect <= 1.70):
        return None, None

    return pts, paper_mask


def warp_a4(img_bgr, quad):
    """ЛР4: виправлення перспективи аркуша А4 у метричну сітку."""
    w_top = np.linalg.norm(quad[1] - quad[0])
    h_left = np.linalg.norm(quad[3] - quad[0])

    # Визначаємо орієнтацію (портретна чи альбомна)
    if w_top > h_left:
        out_w, out_h = int(A4_H_MM * PX_PER_MM), int(A4_W_MM * PX_PER_MM)
    else:
        out_w, out_h = int(A4_W_MM * PX_PER_MM), int(A4_H_MM * PX_PER_MM)

    dst = np.array([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1],
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(img_bgr, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    return warped


def run_baseline(img_bgr, quad):
    """
    Базовий метод (Baseline):
    - Без гомографії (грубий масштаб за обмежувальним прямокутником А4)
    - Звичайне порогування Оцу в градаціях сірого
    - Зв'язні компоненти без вододілу
    """
    if quad is None:
        return [], None

    x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
    roi = img_bgr[y:y + h, x:x + w]
    # Грубий масштаб (мм на піксель) за розмірами рамки А4
    long_side_px = max(w, h)
    short_side_px = min(w, h)
    px_per_mm = 0.5 * (long_side_px / A4_H_MM + short_side_px / A4_W_MM)

    margin = int(BORDER_MARGIN_MM * px_per_mm)
    roi_inner = roi[margin:max(margin + 1, h - margin), margin:max(margin + 1, w - margin)]

    gray = cv2.cvtColor(roi_inner, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area_px = 100.0 * (px_per_mm ** 2)  # менше ~11.3 мм діаметра — шум
    diameters = []
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area >= min_area_px:
            d_mm = 2.0 * np.sqrt(area / np.pi) / px_per_mm
            diameters.append(float(d_mm))

    return sorted(diameters, reverse=True), mask


def run_pipeline(img_bgr, quad):
    """
    Повний конвеєр (ЛР4 + ЛР1 + ЛР7):
    1. ЛР4: гомографія А4 -> 5.0 px/мм
    2. ЛР1: локальна корекція освітлення (Black-Hat на L + Top-Hat на S) + морфологія
    3. ЛР7: перетворення відстані + піки + вододіл для розділення дотичних монет
    """
    if quad is None:
        return [], None, None, None

    warped = warp_a4(img_bgr, quad)
    m = int(BORDER_MARGIN_MM * PX_PER_MM)
    roi = warped[m:-m, m:-m]
    rh, rw = roi.shape[:2]

    # ЛР1: згладжування та локальна оцінка фону (усунення градієнта освітлення)
    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    L = lab[:, :, 0]
    S = hsv[:, :, 1]

    # Оцінюємо плавний фон на зменшеній у 5 разів карті (1 px/мм), ядро 55 мм > 2*d_max
    small_w, small_h = max(1, rw // 5), max(1, rh // 5)
    k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))

    L_small = cv2.resize(L, (small_w, small_h), interpolation=cv2.INTER_AREA)
    bg_L_small = cv2.morphologyEx(L_small, cv2.MORPH_CLOSE, k_bg)
    bg_L_small = cv2.GaussianBlur(bg_L_small, (21, 21), 0)
    bg_L = cv2.resize(bg_L_small, (rw, rh), interpolation=cv2.INTER_LINEAR)

    S_small = cv2.resize(S, (small_w, small_h), interpolation=cv2.INTER_AREA)
    bg_S_small = cv2.morphologyEx(S_small, cv2.MORPH_OPEN, k_bg)
    bg_S_small = cv2.GaussianBlur(bg_S_small, (21, 21), 0)
    bg_S = cv2.resize(bg_S_small, (rw, rh), interpolation=cv2.INTER_LINEAR)

    # Black-Hat для яскравості (монети темніші за локальний фон) і Top-Hat для насиченості
    dark_mask = (cv2.subtract(bg_L, L) > 20).astype(np.uint8) * 255
    color_mask = (cv2.subtract(S, bg_S) > 28).astype(np.uint8) * 255
    bin_mask = cv2.bitwise_or(dark_mask, color_mask)

    # Морфологічне закриття (відблиски) + відкриття (дрібний шум)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k_close, iterations=2)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, k_open, iterations=1)

    # Заповнення внутрішніх дір у контурах
    cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(bin_mask)
    min_blob_px = 100.0 * (PX_PER_MM ** 2)
    for c in cnts:
        if cv2.contourArea(c) >= min_blob_px:
            cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)

    # ЛР7: перетворення відстані + пошук центрів монет + вододіл
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    coords = peak_local_max(
        dist,
        min_distance=int(12.0 * PX_PER_MM),
        threshold_abs=5.5 * PX_PER_MM,
        labels=(filled > 0).astype(np.int32),
    )

    markers = np.zeros(filled.shape, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=2):
        cv2.circle(markers, (c, r), 3, idx, -1)

    sure_bg = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1)
    markers[sure_bg == 0] = 1

    ws_markers = cv2.watershed(roi.copy(), markers)

    diameters = []
    vis = roi.copy()
    for lbl in range(2, len(coords) + 2):
        region = (ws_markers == lbl).astype(np.uint8)
        # Ігноруємо артефакти, що торкаються зовнішнього краю ROI
        if (region[0, :].any() or region[-1, :].any() or
                region[:, 0].any() or region[:, -1].any()):
            continue
        area = int(region.sum())
        if area < min_blob_px:
            continue
        d_mm = 2.0 * np.sqrt(area / np.pi) / PX_PER_MM
        if d_mm > 40.0:
            continue
        diameters.append(float(d_mm))

        c_reg, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if c_reg:
            cv2.drawContours(vis, c_reg, -1, (0, 220, 0), 2)
            M = cv2.moments(c_reg[0])
            if M["m00"] > 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                cv2.putText(vis, f"{d_mm:.1f}", (cx - 22, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 0), 2)

    return sorted(diameters, reverse=True), filled, vis, roi


def match_diameter_errors(pred_d, gt_d):
    """Оптимальне 1-до-1 зіставлення діаметрів (угорський алгоритм) для оцінки похибки."""
    if len(pred_d) == 0 or len(gt_d) == 0:
        return [], []
    cost = np.abs(np.array(pred_d)[:, None] - np.array(gt_d)[None, :])
    r_ind, c_ind = linear_sum_assignment(cost)
    abs_errs = [float(cost[r, c]) for r, c in zip(r_ind, c_ind)]
    rel_errs = [float(cost[r, c] / gt_d[c] * 100.0) for r, c in zip(r_ind, c_ind)]
    return abs_errs, rel_errs


# --- ЗАПУСК ЕКСПЕРИМЕНТУ ---
gt_df = pd.read_csv(GT_CSV)
rows = []
pipe_rel_all, base_rel_all = [], []
saved_vis = {}

for _, row in gt_df.iterrows():
    img_name = row["image"]
    group = row["group"]
    gt_count = int(row["count"])
    gt_coins = [c.strip() for c in row["coins"].split(",")]
    gt_diams = sorted([COIN_DIAMETERS_MM[c] for c in gt_coins], reverse=True)
    assert len(gt_diams) == gt_count, f"Невідповідність count у {img_name}"

    img_path = os.path.join(IMG_DIR, img_name)
    img = cv2.imread(img_path)
    assert img is not None, f"Не знайдено файл {img_path}"

    quad, _ = detect_a4_quad(img)
    a4_ok = quad is not None

    base_d, base_mask = run_baseline(img, quad)
    pipe_d, pipe_mask, pipe_vis, pipe_roi = run_pipeline(img, quad)

    base_abs, base_rel = match_diameter_errors(base_d, gt_diams)
    pipe_abs, pipe_rel = match_diameter_errors(pipe_d, gt_diams)

    if group in ("1_clean", "2_touching"):
        pipe_rel_all.extend(pipe_rel)
        base_rel_all.extend(base_rel)

    rows.append({
        "image": img_name,
        "group": group,
        "a4_detected": a4_ok,
        "gt_count": gt_count,
        "base_count": len(base_d),
        "pipe_count": len(pipe_d),
        "base_count_err": abs(len(base_d) - gt_count),
        "pipe_count_err": abs(len(pipe_d) - gt_count),
        "base_exact": int(len(base_d) == gt_count),
        "pipe_exact": int(len(pipe_d) == gt_count),
        "base_mae_mm": np.mean(base_abs) if base_abs else np.nan,
        "pipe_mae_mm": np.mean(pipe_abs) if pipe_abs else np.nan,
        "base_mape_pct": np.mean(base_rel) if base_rel else np.nan,
        "pipe_mape_pct": np.mean(pipe_rel) if pipe_rel else np.nan,
    })

    if img_name in ("coin_04.jpeg", "coin_18.jpeg", "coin_25.jpeg", "coin_28.jpeg", "coin_30.jpeg"):
        saved_vis[img_name] = (img, base_mask, pipe_mask, pipe_vis, pipe_roi, a4_ok)

res_df = pd.DataFrame(rows)
res_df.to_csv(os.path.join(RESULTS_DIR, "per_image_results.csv"), index=False)

print("=== ПОЗОБРАЖЕННІ РЕЗУЛЬТАТИ ===")
print(res_df[["image", "group", "a4_detected", "gt_count", "base_count", "pipe_count",
              "base_mape_pct", "pipe_mape_pct"]].round(2).to_string(index=False))

summary = res_df.groupby("group", sort=True).agg(
    n_imgs=("image", "count"),
    a4_ok=("a4_detected", "sum"),
    base_exact_pct=("base_exact", lambda s: s.mean() * 100.0),
    pipe_exact_pct=("pipe_exact", lambda s: s.mean() * 100.0),
    base_cnt_mae=("base_count_err", "mean"),
    pipe_cnt_mae=("pipe_count_err", "mean"),
    base_mape_mean=("base_mape_pct", "mean"),
    base_mape_std=("base_mape_pct", "std"),
    pipe_mape_mean=("pipe_mape_pct", "mean"),
    pipe_mape_std=("pipe_mape_pct", "std"),
    pipe_mae_mm=("pipe_mae_mm", "mean"),
).reset_index()

summary.to_csv(os.path.join(RESULTS_DIR, "summary_by_group.csv"), index=False)
print("\n=== ЗВЕДЕНА ТАБЛИЦЯ ПО ГРУПАХ ===")
print(summary.round(2).to_string(index=False))

# --- ВІЗУАЛІЗАЦІЯ 1: Етапи конвеєра на coin_18 (дотичні монети) ---
if "coin_18.jpeg" in saved_vis:
    orig, b_mask, p_mask, p_vis, p_roi, _ = saved_vis["coin_18.jpeg"]
    if p_vis is not None:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        axes[0].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
        axes[0].set_title("1. Оригінал (coin_18)")
        axes[1].imshow(b_mask, cmap="gray")
        axes[1].set_title("2. Baseline (Оцу)")
        axes[2].imshow(p_mask, cmap="gray")
        axes[2].set_title("3. Маска LAB+HSV (ЛР1)")
        axes[3].imshow(cv2.cvtColor(p_vis, cv2.COLOR_BGR2RGB))
        axes[3].set_title("4. Вододіл + діаметри, мм (ЛР7)")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "baseline_vs_pipeline.png"), dpi=300, bbox_inches="tight")
        plt.close()

# --- ВІЗУАЛІЗАЦІЯ 2: 3 випадки відмови ---
fail_keys = [("coin_25.jpeg", "Перекриття (coin_25)"),
             ("coin_28.jpeg", "Довга тінь (coin_28)"),
             ("coin_30.jpeg", "Без аркуша А4 (coin_30)")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (k, title) in zip(axes, fail_keys):
    if k in saved_vis:
        orig, _, _, p_vis, _, ok = saved_vis[k]
        show_img = p_vis if (ok and p_vis is not None) else orig
        ax.imshow(cv2.cvtColor(show_img, cv2.COLOR_BGR2RGB))
        ax.set_title(title + ("" if ok else " [A4 не знайдено]"))
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "failure_cases.png"), dpi=300, bbox_inches="tight")
plt.close()

# --- ВІЗУАЛІЗАЦІЯ 3: Розподіл похибок діаметра по групах ---
valid = res_df.dropna(subset=["pipe_mape_pct"])
groups = valid["group"].unique()
fig, ax = plt.subplots(figsize=(8, 4.5))
data_pipe = [valid[valid["group"] == g]["pipe_mape_pct"].values for g in groups]
data_base = [valid[valid["group"] == g]["base_mape_pct"].dropna().values for g in groups]
pos = np.arange(len(groups))
bp1 = ax.boxplot(data_base, positions=pos - 0.18, widths=0.3, patch_artist=True,
                 boxprops=dict(facecolor="lightcoral", alpha=0.7))
bp2 = ax.boxplot(data_pipe, positions=pos + 0.18, widths=0.3, patch_artist=True,
                 boxprops=dict(facecolor="mediumseagreen", alpha=0.7))
ax.set_xticks(pos)
ax.set_xticklabels(groups)
ax.set_ylabel("Відносна похибка діаметра, MAPE (%)")
ax.set_title("Порівняння точності вимірювання діаметра: Baseline vs Конвеєр")
ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Baseline (Оцу)", "Конвеєр (ЛР1+ЛР4+ЛР7)"])
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "diameter_errors_boxplot.png"), dpi=300, bbox_inches="tight")
plt.close()

print("\nГотово. Рисунки збережено у figures/, таблиці — у results/.")
