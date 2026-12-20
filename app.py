from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import uuid

app = Flask(__name__)
BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / "uploads"
OUTPUT_DIR = BASE / "outputs"
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
ALLOWED = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

def read_image(file_storage, prefix="img"):
    if not file_storage or not file_storage.filename:
        raise ValueError("Silakan pilih gambar terlebih dahulu.")
    ext = Path(secure_filename(file_storage.filename)).suffix.lower()
    if ext not in ALLOWED:
        raise ValueError("Format gambar harus PNG, JPG, JPEG, BMP, atau WEBP.")
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gambar tidak dapat dibaca. Coba gunakan file gambar lain.")
    return img

def save_image(img, label):
    name = f"{label}_{uuid.uuid4().hex[:10]}.png"
    path = OUTPUT_DIR / name
    if img.ndim == 2:
        ok = cv2.imwrite(str(path), img)
    else:
        ok = cv2.imwrite(str(path), img)
    if not ok:
        raise ValueError("Gagal menyimpan hasil gambar.")
    return f"/outputs/{name}"

def save_histogram(img, label):
    name = f"{label}_{uuid.uuid4().hex[:10]}.png"
    path = OUTPUT_DIR / name
    plt.figure(figsize=(7, 3.2))
    if img.ndim == 2:
        plt.hist(img.ravel(), bins=256, range=(0, 256), color="gray")
        plt.title("Histogram Grayscale")
    else:
        colors = ("b", "g", "r")
        labels = ("Blue", "Green", "Red")
        for i, (color, text) in enumerate(zip(colors, labels)):
            hist = cv2.calcHist([img], [i], None, [256], [0, 256])
            plt.plot(hist, color=color, label=text)
        plt.title("Histogram RGB")
        plt.legend()
    plt.xlim(0, 255)
    plt.xlabel("Intensitas piksel")
    plt.ylabel("Jumlah piksel")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    return f"/outputs/{name}"

def match_histogram(source, reference):
    # Histogram matching per-channel untuk citra berwarna.
    result = np.empty_like(source)
    for ch in range(3):
        src_hist = np.bincount(source[:, :, ch].ravel(), minlength=256)
        ref_hist = np.bincount(reference[:, :, ch].ravel(), minlength=256)
        src_cdf = src_hist.cumsum().astype(np.float64)
        ref_cdf = ref_hist.cumsum().astype(np.float64)
        src_cdf /= src_cdf[-1]
        ref_cdf /= ref_cdf[-1]
        lut = np.interp(src_cdf, ref_cdf, np.arange(256)).clip(0, 255).astype(np.uint8)
        result[:, :, ch] = lut[source[:, :, ch]]
    return result

def add_salt_pepper(img, amount):
    out = img.copy()
    total = int(amount * img.shape[0] * img.shape[1])
    rng = np.random.default_rng()
    ys = rng.integers(0, img.shape[0], total)
    xs = rng.integers(0, img.shape[1], total)
    half = total // 2
    out[ys[:half], xs[:half]] = 0
    out[ys[half:], xs[half:]] = 255
    return out

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/process", methods=["POST"])
def process():
    try:
        img = read_image(request.files.get("image"))
        second_file = request.files.get("image2")
        second = read_image(second_file, "second") if second_file and second_file.filename else None
        category = request.form.get("category", "warna")
        operation = request.form.get("operation", "")
        result = None
        second_result = None
        description = ""
        extra_image = None
        hist_url = None

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if category == "warna":
            if operation == "gray":
                result = gray
                description = "RGB dikonversi menjadi grayscale (skala keabuan)."
            elif operation == "binary":
                threshold = int(request.form.get("threshold", 127))
                _, result = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
                description = f"Thresholding global dengan ambang {threshold}."
            elif operation == "hsv":
                result = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                # HSV tidak ditampilkan langsung sebagai warna BGR; ubah kembali untuk preview.
                result = cv2.cvtColor(result, cv2.COLOR_HSV2BGR)
                description = "Citra dikonversi ke ruang warna HSV. Preview dikonversi kembali agar dapat ditampilkan."
            elif operation == "ycbcr":
                result = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
                result = cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)
                description = "Citra dikonversi ke YCbCr (OpenCV menggunakan urutan kanal Y, Cr, Cb). Preview dikonversi kembali."
        elif category == "piksel":
            if operation in {"add", "subtract", "multiply", "divide", "and", "or", "xor"}:
                if second is None:
                    raise ValueError("Operasi ini memerlukan gambar kedua. Pilih Gambar Pembanding.")
                second = cv2.resize(second, (img.shape[1], img.shape[0]))
                if operation == "add":
                    result = cv2.add(img, second); description = "Penjumlahan dua citra dengan saturasi pada rentang 0–255."
                elif operation == "subtract":
                    result = cv2.subtract(img, second); description = "Pengurangan dua citra."
                elif operation == "multiply":
                    result = cv2.multiply(img, second, scale=1/255); description = "Perkalian piksel dua citra dengan skala 1/255."
                elif operation == "divide":
                    denom = second.astype(np.float32)
                    denom[denom == 0] = 1
                    result = np.clip(img.astype(np.float32) / denom * 255, 0, 255).astype(np.uint8)
                    description = "Pembagian piksel; nilai pembagi nol diamankan."
                elif operation == "and":
                    result = cv2.bitwise_and(img, second); description = "Operasi logika AND pada dua citra."
                elif operation == "or":
                    result = cv2.bitwise_or(img, second); description = "Operasi logika OR pada dua citra."
                elif operation == "xor":
                    result = cv2.bitwise_xor(img, second); description = "Operasi logika XOR pada dua citra."
            elif operation == "not":
                result = cv2.bitwise_not(img); description = "Operasi NOT membalik bit setiap piksel."
            elif operation == "brightness":
                value = int(request.form.get("value", 30))
                result = cv2.convertScaleAbs(img, alpha=1, beta=value)
                description = f"Brightness diubah dengan penambahan nilai {value}."
            elif operation == "contrast":
                alpha = float(request.form.get("alpha", 1.5))
                result = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
                description = f"Contrast menggunakan faktor alpha {alpha}."
            elif operation == "negative":
                result = 255 - img; description = "Image Negative: setiap nilai piksel menjadi 255 dikurangi nilai awal."
            elif operation == "global":
                threshold = int(request.form.get("threshold", 127))
                _, result = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
                description = f"Global Thresholding dengan ambang {threshold}."
            elif operation == "adaptive":
                block = int(request.form.get("block", 11))
                if block % 2 == 0: block += 1
                block = max(3, block)
                result = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, block, 2)
                description = f"Adaptive Thresholding menggunakan blok {block}."
        elif category == "histogram":
            if operation == "gray_hist":
                hist_url = save_histogram(gray, "hist_gray")
                result = gray; description = "Histogram grayscale dihitung dari distribusi intensitas 0–255."
            elif operation == "rgb_hist":
                hist_url = save_histogram(img, "hist_rgb")
                result = img; description = "Histogram masing-masing kanal warna ditampilkan."
            elif operation == "normalized":
                hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
                hist = hist / hist.sum()
                fig_path = OUTPUT_DIR / f"hist_norm_{uuid.uuid4().hex[:10]}.png"
                plt.figure(figsize=(7, 3.2)); plt.plot(hist); plt.title("Histogram Normalisasi")
                plt.xlabel("Intensitas"); plt.ylabel("Proporsi"); plt.xlim(0,255); plt.tight_layout()
                plt.savefig(fig_path, dpi=130); plt.close()
                hist_url = f"/outputs/{fig_path.name}"
                result = gray; description = "Histogram grayscale dinormalisasi sehingga jumlah seluruh probabilitas bernilai 1."
            elif operation == "stretch":
                result = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
                hist_url = save_histogram(result, "hist_stretch")
                description = "Histogram stretching memperluas rentang intensitas menjadi 0–255."
            elif operation == "matching":
                if second is None:
                    raise ValueError("Histogram Matching memerlukan Gambar Referensi sebagai gambar kedua.")
                second = cv2.resize(second, (img.shape[1], img.shape[0]))
                result = match_histogram(img, second)
                hist_url = save_histogram(result, "hist_matching")
                description = "Histogram citra pertama disesuaikan mengikuti distribusi histogram citra referensi."
        elif category == "geometri":
            h, w = img.shape[:2]
            if operation == "translate":
                tx = int(request.form.get("tx", 50)); ty = int(request.form.get("ty", 30))
                matrix = np.float32([[1, 0, tx], [0, 1, ty]])
                result = cv2.warpAffine(img, matrix, (w, h))
                description = f"Translasi horizontal {tx} piksel dan vertikal {ty} piksel."
            elif operation == "rotate":
                angle = float(request.form.get("angle", 45))
                matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
                result = cv2.warpAffine(img, matrix, (w, h))
                description = f"Rotasi sebesar {angle} derajat."
            elif operation == "scale":
                factor = float(request.form.get("scale", 1.5))
                nw, nh = max(1, int(w*factor)), max(1, int(h*factor))
                resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
                # Batasi preview ke dimensi asli agar tata letak tetap rapi.
                result = cv2.resize(resized, (w, h)) if nw > w or nh > h else resized
                description = f"Scaling dengan faktor {factor}. Preview disesuaikan ke ukuran kanvas awal jika membesar."
            elif operation == "flip_h":
                result = cv2.flip(img, 1); description = "Flipping horizontal (kiri-kanan)."
            elif operation == "flip_v":
                result = cv2.flip(img, 0); description = "Flipping vertikal (atas-bawah)."
        elif category == "pemulihan":
            amount = float(request.form.get("amount", 0.05))
            amount = min(max(amount, 0.001), 0.5)
            noisy = add_salt_pepper(img, amount)
            k = int(request.form.get("kernel", 3))
            if k not in (3, 5, 7): k = 3
            restored = cv2.medianBlur(noisy, k)
            result = restored
            extra_image = save_image(noisy, "salt_pepper")
            description = (f"Salt-and-Pepper Noise ditambahkan dengan tingkat {amount:.3f}; "
                           f"Median Filter kernel {k}x{k} digunakan untuk restorasi.")
        else:
            raise ValueError("Kategori fitur tidak dikenali.")

        if result is None:
            raise ValueError("Operasi belum dipilih atau belum tersedia.")
        result_url = save_image(result, "hasil")
        original_url = save_image(img, "asli")
        return render_template("index.html", result_url=result_url, original_url=original_url,
                               noisy_url=extra_image, hist_url=hist_url, description=description,
                               selected_category=category, selected_operation=operation)
    except Exception as e:
        return render_template("index.html", error=str(e)), 400

@app.route("/outputs/<path:filename>")
def outputs(filename):
    from flask import send_from_directory
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == "__main__":
    app.run(debug=True)
