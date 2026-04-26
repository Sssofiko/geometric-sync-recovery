import cv2
import numpy as np
import os
from pathlib import Path


# --- НАСТРОЙКИ ---
INPUT_FOLDER = "full_dataset/test/images"
OUTPUT_FOLDER = "results_crop_basic"


def order_points(pts):
    """
    Упорядочивает координаты точек в порядке:
    top-left, top-right, bottom-right, bottom-left
    """
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform(image, pts):
    """
    Вырезает и выпрямляет прямоугольную область, заданную 4 точками pts
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped


def make_side_by_side(original, warped, max_height=700):
    """
    Делает картинку: слева оригинал, справа результат.
    Подгоняет обе картинки по высоте.
    """
    h1, w1 = original.shape[:2]
    h2, w2 = warped.shape[:2]

    scale1 = max_height / h1
    scale2 = max_height / h2

    new_w1 = int(w1 * scale1)
    new_w2 = int(w2 * scale2)

    orig_resized = cv2.resize(original, (new_w1, max_height))
    warped_resized = cv2.resize(warped, (new_w2, max_height))

    combined = np.hstack([orig_resized, warped_resized])
    return combined


def process_image(image_path, output_folder):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Ошибка: не удалось загрузить {image_path}")
        return

    filename = image_path.stem

    # 1. Предобработка
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    # 2. Замыкание разрывов
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)

    # 3. Поиск контуров
    contours, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print(f"[{image_path.name}] Контуры не найдены")
        return

    # 4. Самый большой контур
    c = max(contours, key=cv2.contourArea)

    # 5. Повернутый прямоугольник
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    box = np.array(box, dtype="float32")

    # 6. Перспективное преобразование
    warped_img = four_point_transform(image, box)

    # 7. Сохраняем только выпрямленное изображение
    cropped_path = Path(output_folder) / f"{filename}_cropped.png"
    cv2.imwrite(str(cropped_path), warped_img)

    # 8. Рисуем контур на оригинале
    visualization = image.copy()
    box_int = np.int32(box)
    cv2.drawContours(visualization, [box_int], -1, (0, 255, 0), 3)

    # 9. Делаем картинку: слева оригинал, справа результат
    side_by_side = make_side_by_side(visualization, warped_img)
    compare_path = Path(output_folder) / f"{filename}_compare.png"
    cv2.imwrite(str(compare_path), side_by_side)

    print(f"[OK] {image_path.name}")
    print(f"  cropped: {cropped_path}")
    print(f"  compare: {compare_path}")


def process_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    input_path = Path(input_folder)
    image_files = sorted(list(input_path.glob("*.jpg")) + list(input_path.glob("*.jpeg")) + list(input_path.glob("*.png")))

    if not image_files:
        print(f"В папке {input_folder} не найдено изображений")
        return

    print(f"Найдено {len(image_files)} изображений")

    for image_path in image_files:
        process_image(image_path, output_folder)

    print("Готово")


if __name__ == "__main__":
    process_folder(INPUT_FOLDER, OUTPUT_FOLDER)