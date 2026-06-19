import cv2
import numpy as np
import sys
import csv
from pathlib import Path
from skimage.feature import peak_local_max


# ==========================================================
# PARAMETRY GŁÓWNE
# ==========================================================

#Analizować można pojedynczy plik lub cały folder

INPUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "121004.bmp"

OUTPUT_DIR = "wyniki_analizy"


# ==========================================================
# OBSZAR ANALIZY ROI
# ==========================================================

ROI_LEFT_FRACTION = 0.25
ROI_RIGHT_FRACTION = 0.75

ROI_TOP_FRACTION = 0
ROI_BOTTOM_FRACTION = 1


# ==========================================================
# PARAMETRY DETEKCJI
# ==========================================================

# Główny próg detekcji.
LOCAL_Z_THRESHOLD = 2.25

# Minimalna odległość między wykrytymi punktami.
MIN_DISTANCE = 6

# Filtr odrzucający struktury liniowe.
MIN_BLOBNESS_RATIO = 0.1

# Promień kółka rysowanego na obrazie wynikowym.
DRAW_RADIUS = 3


# ==========================================================
# PARAMETRY USUWANIA PASÓW
# ==========================================================

SIGMA_Y_STRIPE_TREND = 25

# Korekcja tła.
BACKGROUND_SIGMA = 80

# Tłumienie długich poziomych struktur na mapie detekcji.
HORIZONTAL_LINE_KERNEL = 45
LINE_SUPPRESSION_STRENGTH = 0.35


# ==========================================================
# PARAMETRY MAPY KOMÓRKOWOŚCI
# ==========================================================

MORPH_KERNELS = (7, 11, 15, 21)

TOPHAT_WEIGHT = 0.20
BLACKHAT_WEIGHT = 0.65

DOG_BRIGHT_WEIGHT = 0.15
DOG_DARK_WEIGHT = 0.65


# ==========================================================
# MASKA DUŻYCH ARTEFAKTÓW
# ==========================================================

USE_ARTIFACT_MASK = True

ARTIFACT_DARK_THRESHOLD = 38
ARTIFACT_AREA_BIG = 2500
ARTIFACT_AREA_ELONGATED = 500
ARTIFACT_ELONGATION = 5.0


# ==========================================================
# FUNKCJE POMOCNICZE
# ==========================================================

def robust_normalize(img, low=0.5, high=99.5):
    p_low, p_high = np.percentile(img, (low, high))
    out = (img - p_low) / (p_high - p_low + 1e-6)
    out = np.clip(out, 0, 1)
    return out


def to_uint8_image(img):

    if img.dtype == np.uint8:
        return img.copy()

    img_f = img.astype(np.float32)
    img_n = robust_normalize(img_f, 0.5, 99.5)
    return (img_n * 255).astype(np.uint8)


def local_zscore(img, sigma=30):
    mean = cv2.GaussianBlur(img, (0, 0), sigma)
    mean2 = cv2.GaussianBlur(img * img, (0, 0), sigma)

    std = np.sqrt(np.maximum(mean2 - mean * mean, 1e-6))
    z = (img - mean) / (std + 1e-6)

    return z


def blobness_ratio(img_f, y, x, r=6):


    h, w = img_f.shape

    y1 = max(0, y - r)
    y2 = min(h, y + r + 1)
    x1 = max(0, x - r)
    x2 = min(w, x + r + 1)

    patch = img_f[y1:y2, x1:x2]

    if patch.shape[0] < 5 or patch.shape[1] < 5:
        return 0.0

    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)

    A = np.sum(gx * gx)
    B = np.sum(gx * gy)
    C = np.sum(gy * gy)

    trace = A + C
    det = A * C - B * B

    if trace <= 1e-8:
        return 0.0

    tmp = np.sqrt(max(trace * trace - 4 * det, 0.0))

    lambda1 = 0.5 * (trace + tmp)
    lambda2 = 0.5 * (trace - tmp)

    ratio = lambda2 / (lambda1 + 1e-8)

    return float(ratio)


def get_input_files(input_path):
    input_path = Path(input_path)

    if input_path.is_file():
        return [input_path]

    if input_path.is_dir():
        allowed_extensions = {
            ".bmp",
            ".png",
            ".jpg",
            ".jpeg",
            ".tif",
            ".tiff"
        }

        files = []

        for file in input_path.iterdir():
            if file.is_file() and file.suffix.lower() in allowed_extensions:
                files.append(file)

        return sorted(files)

    raise FileNotFoundError(f"Nie znaleziono pliku lub folderu: {input_path}")


# ==========================================================
# GŁÓWNA FUNKCJA ANALIZY JEDNEGO OBRAZU
# ==========================================================

def analyze_image(image_path, output_dir):
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------
    # 1. Wczytanie obrazu
    # ------------------------------------------------------

    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

    if img is None:
        raise IOError(f"Nie można wczytać obrazu: {image_path}")

    if len(img.shape) == 3:
        gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray_raw = img.copy()

    gray = to_uint8_image(gray_raw)

    h, w = gray.shape
    f = gray.astype(np.float32)


    # ------------------------------------------------------
    # 2. Usunięcie poziomych pasków
    # ------------------------------------------------------

    row_profile = np.median(f, axis=1)

    row_trend = cv2.GaussianBlur(
        row_profile.reshape(-1, 1),
        (0, 0),
        sigmaX=1,
        sigmaY=SIGMA_Y_STRIPE_TREND
    ).ravel()

    stripe_pattern = row_profile - row_trend

    destriped = f - stripe_pattern[:, None]


    # ------------------------------------------------------
    # 3. Wyrównanie tła / flat-field
    # ------------------------------------------------------

    background = cv2.GaussianBlur(
        destriped,
        (0, 0),
        BACKGROUND_SIGMA
    )

    flat = destriped / (background + 1e-6)
    flat = flat * np.median(background)

    flat_norm = robust_normalize(flat, 0.5, 99.5)
    flat8 = (flat_norm * 255).astype(np.uint8)


    # ------------------------------------------------------
    # 4. Zwiększenie lokalnego kontrastu
    # ------------------------------------------------------

    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(16, 16)
    )

    enhanced = clahe.apply(flat8)
    enhanced_f = enhanced.astype(np.float32) / 255.0


    # ------------------------------------------------------
    # 5. Mapa komórkowości
    # ------------------------------------------------------

    cellness = np.zeros_like(enhanced_f, dtype=np.float32)

    for k in MORPH_KERNELS:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (k, k)
        )

        top_hat = cv2.morphologyEx(
            enhanced,
            cv2.MORPH_TOPHAT,
            kernel
        ).astype(np.float32) / 255.0

        black_hat = cv2.morphologyEx(
            enhanced,
            cv2.MORPH_BLACKHAT,
            kernel
        ).astype(np.float32) / 255.0

        cellness += TOPHAT_WEIGHT * top_hat
        cellness += BLACKHAT_WEIGHT * black_hat


    g1 = cv2.GaussianBlur(enhanced_f, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(enhanced_f, (0, 0), 4.0)

    dog_bright = np.clip(g1 - g2, 0, None)
    dog_dark = np.clip(g2 - g1, 0, None)

    cellness += DOG_BRIGHT_WEIGHT * dog_bright
    cellness += DOG_DARK_WEIGHT * dog_dark

    cellness = cv2.GaussianBlur(cellness, (3, 3), 0)


    # ------------------------------------------------------
    # 6. Tłumienie poziomych linii na mapie detekcji
    # ------------------------------------------------------

    cellness_norm = robust_normalize(cellness, 0.5, 99.5)
    cellness8 = (cellness_norm * 255).astype(np.uint8)

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (HORIZONTAL_LINE_KERNEL, 1)
    )

    horizontal_lines = cv2.morphologyEx(
        cellness8,
        cv2.MORPH_OPEN,
        horizontal_kernel
    ).astype(np.float32) / 255.0

    cellness_supp = np.clip(
        cellness_norm - LINE_SUPPRESSION_STRENGTH * horizontal_lines,
        0,
        None
    )


    # ------------------------------------------------------
    # 7. Lokalny score
    # ------------------------------------------------------

    score = local_zscore(cellness_supp, sigma=30)


    # ------------------------------------------------------
    # 8. Granice obrazu
    # ------------------------------------------------------

    x_min = int(w * ROI_LEFT_FRACTION)
    x_max = int(w * ROI_RIGHT_FRACTION)

    y_min = int(h * ROI_TOP_FRACTION)
    y_max = int(h * ROI_BOTTOM_FRACTION)

    roi_mask = np.zeros_like(gray, dtype=np.uint8)
    roi_mask[y_min:y_max, x_min:x_max] = 1


    # ------------------------------------------------------
    # 9. Maska dużych ciemnych artefaktów
    # ------------------------------------------------------

    artifact_mask = np.zeros_like(gray, dtype=np.uint8)

    if USE_ARTIFACT_MASK:
        local_bg = cv2.GaussianBlur(flat8, (0, 0), 35)
        dark_diff = local_bg.astype(np.int16) - flat8.astype(np.int16)

        dark_mask = (dark_diff > ARTIFACT_DARK_THRESHOLD).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            dark_mask,
            connectivity=8
        )

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            ww = stats[i, cv2.CC_STAT_WIDTH]
            hh = stats[i, cv2.CC_STAT_HEIGHT]

            elongation = max(ww, hh) / (min(ww, hh) + 1e-6)

            if area > ARTIFACT_AREA_BIG or (
                area > ARTIFACT_AREA_ELONGATED and elongation > ARTIFACT_ELONGATION
            ):
                artifact_mask[labels == i] = 1

        artifact_mask = cv2.dilate(
            artifact_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            iterations=1
        )

    valid_mask = (roi_mask == 1) & (artifact_mask == 0)


    # ------------------------------------------------------
    # 10. Detekcja lokalnych maksimów
    # ------------------------------------------------------

    coords_raw = peak_local_max(
        score,
        min_distance=MIN_DISTANCE,
        threshold_abs=LOCAL_Z_THRESHOLD,
        exclude_border=10,
        labels=valid_mask.astype(np.uint8)
    )


    # ------------------------------------------------------
    # 11. Filtr blobness
    # ------------------------------------------------------

    coords = []

    for y, x in coords_raw:
        b = blobness_ratio(enhanced_f, int(y), int(x), r=6)

        if b >= MIN_BLOBNESS_RATIO:
            coords.append((int(y), int(x)))

    coords = np.array(coords)

    # ------------------------------------------------------
    # 12. Wizualizacja
    # ------------------------------------------------------

    # Tworzy obraz wyostrzony z naniesionymi wykryciami
    enhanced_overlay = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    for y, x in coords:
        cv2.circle(
            enhanced_overlay,
            (x, y),
            DRAW_RADIUS,
            (0, 255, 0),
            1
        )

    # Granice obrazu jako niebieski prostokąt
    cv2.rectangle(
        enhanced_overlay,
        (x_min, y_min),
        (x_max, y_max),
        (255, 0, 0),
        2
    )

    # ------------------------------------------------------
    # 13. Zapis wyników
    # ------------------------------------------------------

    stem = image_path.stem
    out_enhanced = output_dir / f"{stem}_detected_enhanced.png"
    cv2.imwrite(str(out_enhanced), enhanced_overlay)


    result = {
        "file": image_path.name,
        "count": len(coords),
        "raw_candidates": len(coords_raw),
        "output_enhanced": str(out_enhanced)
    }

    return result
    # ------------------------------------------------------
    # 14. Zwrot wyniku
    # ------------------------------------------------------

    result = {
        "file": image_path.name,
        "count": len(coords),
        "raw_candidates": len(coords_raw),
        "output_original": str(out_original),
        "output_enhanced": str(out_enhanced),
        "csv": str(out_csv)
    }

    return result


# ==========================================================
# URUCHOMIENIE PROGRAMU
# ==========================================================

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = get_input_files(INPUT_PATH)

    if len(files) == 0:
        print("Nie znaleziono obrazów do analizy.")
        return

    summary_path = output_dir / "summary.csv"

    results = []

    print("Rozpoczynam analizę...")
    print(f"Liczba plików: {len(files)}")
    print()

    for file_path in files:
        print(f"Analiza: {file_path.name}")

        result = analyze_image(file_path, output_dir)
        results.append(result)

        print(f"  Liczba komórek przed filtrem: {result['raw_candidates']}")
        print(f"  Liczba wykrytych komórek po filtrze: {result['count']}")
        print()

    with open(summary_path, "w", newline="") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["file", "count", "raw_candidates"])

        for r in results:
            writer.writerow([
                r["file"],
                r["count"],
                r["raw_candidates"]
            ])

    print("Gotowe.")
    print(f"Wyniki zapisano w folderze: {OUTPUT_DIR}")
    print(f"Podsumowanie: {summary_path}")
    print()
    print("Użyte parametry:")
    print(f"ROI_LEFT_FRACTION: {ROI_LEFT_FRACTION}")
    print(f"ROI_RIGHT_FRACTION: {ROI_RIGHT_FRACTION}")
    print(f"ROI_TOP_FRACTION: {ROI_TOP_FRACTION}")
    print(f"ROI_BOTTOM_FRACTION: {ROI_BOTTOM_FRACTION}")
    print(f"LOCAL_Z_THRESHOLD: {LOCAL_Z_THRESHOLD}")
    print(f"MIN_DISTANCE: {MIN_DISTANCE}")
    print(f"MIN_BLOBNESS_RATIO: {MIN_BLOBNESS_RATIO}")
    print(f"LINE_SUPPRESSION_STRENGTH: {LINE_SUPPRESSION_STRENGTH}")


if __name__ == "__main__":
    main()