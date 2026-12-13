
import argparse
import os
import cv2
import numpy as np

IMAGE_FOLDER = r"C:\Users\HP\OneDrive\Desktop\groupnineface" 
SIZE = (64, 64)            
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".pgm", ".tif", ".tiff")



def prepare(img, detect=False):
    """Grayscale -> (optional) face crop -> resize -> equalize."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if detect:
        faces = face_detector().detectMultiScale(img, 1.1, 5)
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3]) 
            img = img[y:y + h, x:x + w]
    img = cv2.resize(img, SIZE)
    img = cv2.equalizeHist(img)  
    return img


def has_subfolders(folder):
    return any(os.path.isdir(os.path.join(folder, e)) for e in os.listdir(folder))


def load_folder(folder, detect=False):
    """Returns images, labels, names, files.
    Sub-folders -> one label per person. Loose images -> each image is its own item."""
    if not os.path.isdir(folder):
        raise SystemExit(f"Folder '{folder}' not found (looked in {os.getcwd()}).")
    images, labels, names, files = [], [], [], []

    def add(path, label):
        img = cv2.imread(path)
        if img is None:
            return
        images.append(prepare(img, detect))
        labels.append(label)
        files.append(os.path.relpath(path, folder))

    entries = sorted(os.listdir(folder))
    if has_subfolders(folder):
        for person in entries:
            pdir = os.path.join(folder, person)
            if not os.path.isdir(pdir):
                continue
            names.append(person)
            for f in sorted(os.listdir(pdir)):
                if f.lower().endswith(EXTS):
                    add(os.path.join(pdir, f), len(names) - 1)
    else:
        for f in entries:
            if f.lower().endswith(EXTS):
                add(os.path.join(folder, f), len(images))
                names.append(f)
    return images, np.array(labels), names, files


def load_olivetti():
    """Download the Olivetti faces dataset (400 images, 40 people, 10 each).
    scikit-learn fetches it from the internet the first time and caches it."""
    from sklearn.datasets import fetch_olivetti_faces
    data = fetch_olivetti_faces(shuffle=False) 
    images = [prepare((im * 255).astype(np.uint8)) for im in data.images]
    names = [f"person{p}" for p in range(data.target.max() + 1)]
    files = [f"olivetti_{i}" for i in range(len(images))]
    return images, data.target, names, files


def synthetic(n_people=8, per_person=8, seed=0):
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for p in range(n_people):
        base = rng.integers(0, 256, (SIZE[1], SIZE[0])).astype(np.float32)
        base = cv2.GaussianBlur(base, (9, 9), 3)        
        for _ in range(per_person):
            noisy = base + rng.normal(0, 8, base.shape)
            images.append(np.clip(noisy, 0, 255).astype(np.uint8))
            labels.append(p)
    names = [f"person{p}" for p in range(n_people)]
    files = [f"synthetic_{i}" for i in range(len(images))]
    return images, np.array(labels), names, files


# ---------------------------------------------------------- 2. VECTORIZATION
def vectorize(images):
    """Stack images into a matrix: one flattened image per row."""
    return np.array([im.flatten() for im in images], dtype=np.float32)


# ------------------------------------------------------------- 3. EIGENFACES
class Eigenfaces:
    def __init__(self, k=30):
        self.k = k

    def fit(self, X, y):
        # cv2.PCACompute2 centers the data, computes the covariance structure
        # (via SVD internally) and returns mean, eigenvectors and eigenvalues.
        self.mean, self.eigvecs, self.eigvals = cv2.PCACompute2(
            X, mean=None, maxComponents=self.k)
        self.mean = self.mean.reshape(1, -1)
        self.train_proj = cv2.PCAProject(X, self.mean, self.eigvecs)  # (n, k)
        self.train_labels = y
        return self

    def project(self, X):
        return cv2.PCAProject(X, self.mean, self.eigvecs)

    def reconstruct(self, X):
        return cv2.PCABackProject(self.project(X), self.mean, self.eigvecs)

    def predict(self, X):
        P = self.project(X)
        preds, dists = [], []
        for p in P:
            d = np.linalg.norm(self.train_proj - p, axis=1)
            i = d.argmin()
            preds.append(self.train_labels[i])
            dists.append(d[i])
        return np.array(preds), np.array(dists)


# ----------------------------------------------------------------- 4. OUTPUT
def to_img(vec):
    """Scale any float vector to a viewable 0-255 image."""
    v = vec.reshape(SIZE[1], SIZE[0])
    return cv2.normalize(v, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def save_montages(model, X_show):
    tiles = [to_img(model.mean)] + [to_img(e) for e in model.eigvecs[:8]]
    cv2.imwrite("eigenfaces.png", np.hstack(tiles))

    n = min(6, len(X_show))
    rec = model.reconstruct(X_show[:n])
    top = np.hstack([to_img(x) for x in X_show[:n]])
    bottom = np.hstack([to_img(r) for r in rec])
    cv2.imwrite("reconstruction.png", np.vstack([top, bottom]))
    print("Saved eigenfaces.png (mean + 8 eigenfaces) and "
          "reconstruction.png (top: original, bottom: reconstructed)")


def compare_reconstruction(model, X, files, held_out, limit=16, per_row=8,
                           out="comparison.png"):
    """Compare each image with its reconstruction from k eigenfaces.
    Prints MSE / PSNR per image and saves a picture:
        row 1 = original, row 2 = reconstruction, row 3 = difference (x3 brightness)"""
    n = min(len(X), limit)
    orig = np.clip(X[:n], 0, 255)
    rec = np.clip(model.reconstruct(X[:n]), 0, 255)

    mse = ((orig - rec) ** 2).mean(axis=1)                  
    psnr = 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-9))  

    print(f"\nOriginal vs reconstruction using {model.k} eigenfaces "
          f"(lower MSE / higher PSNR = closer):")
    print(f"{'#':>3}  {'image':<32} {'MSE':>8} {'PSNR dB':>8}")
    for i in range(n):
        tag = "  (held out)" if held_out[i] else ""
        print(f"{i:>3}  {files[i][-32:]:<32} {mse[i]:>8.1f} {psnr[i]:>8.1f}{tag}")
    print(f"Average MSE {mse.mean():.1f}, average PSNR {psnr.mean():.1f} dB"
          + (f"  (showing first {n} of {len(X)} images)" if n < len(X) else ""))

    def tile(vec, label=None):
        t = cv2.resize(vec.reshape(SIZE[1], SIZE[0]).astype(np.uint8), None, fx=2, fy=2,
                       interpolation=cv2.INTER_NEAREST)
        if label is not None:
            cv2.putText(t, str(label), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        return t

    blank = np.zeros((SIZE[1] * 2, SIZE[0] * 2), np.uint8)
    blocks = []
    for start in range(0, n, per_row):
        idx = list(range(start, min(start + per_row, n)))
        pad = [blank] * (per_row - len(idx))
        row_o = np.hstack([tile(orig[i], i) for i in idx] + pad)
        row_r = np.hstack([tile(rec[i]) for i in idx] + pad)
        row_d = np.hstack([tile(np.clip(np.abs(orig[i] - rec[i]) * 3, 0, 255)) for i in idx] + pad)
        blocks.append(np.vstack([row_o, row_r, row_d]))
        blocks.append(np.full((6, row_o.shape[1]), 128, np.uint8))   # separator
    cv2.imwrite(out, np.vstack(blocks[:-1]))
    print(f"Saved {out}  (rows per group: original / reconstruction / difference)")


def auto_threshold(model, test_dists=None):
    """Distance above which a face is called 'unknown'."""
    if test_dists is not None and len(test_dists):
        d = test_dists
    else:   # no held-out images: use each training face's nearest *other* face
        P = model.train_proj
        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
        np.fill_diagonal(D, np.inf)
        d = D.min(axis=1)
    return float(np.percentile(d, 95) * 1.5)

# ------------------------------------------------------------ 5. WEBCAM MODES
def face_detector():
    det = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if det.empty():
        raise SystemExit("Face detector file not found. Install with: pip install opencv-python")
    return det


def open_camera(index=0):
    cam = cv2.VideoCapture(index)
    if not cam.isOpened():
        raise SystemExit("Could not open the camera. Check that no other app is using it, "
                         "and that your OS allows camera access for the terminal/IDE.")
    return cam


def enroll(name, folder, count=10):
    """Capture `count` face photos from the webcam into folder/name/."""
    out = os.path.join(folder, name)
    os.makedirs(out, exist_ok=True)
    cam, det, saved = open_camera(), face_detector(), 0
    print("Look at the camera. Press SPACE to capture a photo, q to quit.")
    while saved < count:
        ok, frame = cam.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = det.detectMultiScale(gray, 1.1, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{name}: {saved}/{count}  (SPACE = capture)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Enroll", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            cv2.imwrite(os.path.join(out, f"{saved}.jpg"), gray[y:y + h, x:x + w])
            saved += 1
    cam.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} photos to {out}")


def run_camera(model, names, threshold):
    """Live loop: detect faces, project into face space, find the nearest known face."""
    cam, det = open_camera(), face_detector()
    print("Camera running. Press q to quit.")
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for (x, y, w, h) in det.detectMultiScale(gray, 1.1, 5):
            v = vectorize([prepare(gray[y:y + h, x:x + w])])
            pred, dist = model.predict(v)
            known = dist[0] < threshold
            label = f"{names[pred[0]]} ({dist[0]:.0f})" if known else f"unknown ({dist[0]:.0f})"
            color = (0, 255, 0) if known else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("Eigenfaces - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


# ------------------------------------------------------------------- 6. MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", help=f"image folder (default: {IMAGE_FOLDER})")
    ap.add_argument("--demo", action="store_true", help="offline synthetic data")
    ap.add_argument("--k", type=int, default=30, help="number of eigenfaces")
    ap.add_argument("--detect", action="store_true", help="crop face with Haar cascade")
    ap.add_argument("--camera", action="store_true", help="live webcam matching")
    ap.add_argument("--enroll", metavar="NAME", help="capture webcam photos for NAME")
    ap.add_argument("--threshold", type=float, help="max distance to count as a match")
    ap.add_argument("--max-compare", type=int, default=16,
                    help="how many images to show in comparison.png")
    ap.add_argument("--match", help="path to a new image to identify")
    args = ap.parse_args()

    # choose where images come from
    if args.folder:
        folder = args.folder
    elif not args.demo and os.path.isdir(IMAGE_FOLDER):
        folder = IMAGE_FOLDER
    else:
        folder = None

    if args.enroll:
        enroll(args.enroll, folder or IMAGE_FOLDER)
        return

    if folder:
        print(f"Loading images from '{folder}'...")
        images, y, names, files = load_folder(folder, args.detect)
        labeled = has_subfolders(folder)
    elif args.demo:
        images, y, names, files = synthetic()
        labeled = True
    else:
        print(f"Folder '{IMAGE_FOLDER}' not found -> downloading Olivetti demo faces...")
        images, y, names, files = load_olivetti()
        labeled = True

    if len(images) < 3:
        raise SystemExit(f"Need at least 3 readable images, found {len(images)}.")

    X = vectorize(images)

    # labeled data: hold out every 4th image to test matching on unseen images.
    # loose images: use all of them to build the eigenfaces.
    idx = np.arange(len(X))
    test_mask = (idx % 4 == 3) if labeled else np.zeros(len(X), bool)
    X_tr, y_tr = X[~test_mask], y[~test_mask]

    k = min(args.k, len(X_tr) - 1)
    model = Eigenfaces(k).fit(X_tr, y_tr)
    print(f"{len(X)} images, {X.shape[1]} pixels each, {k} eigenfaces")

    test_dists = None
    if test_mask.any():
        preds, test_dists = model.predict(X[test_mask])
        print(f"Matching accuracy on unseen images: {(preds == y[test_mask]).mean():.1%}")

    save_montages(model, X[test_mask] if test_mask.any() else X)
    compare_reconstruction(model, X, files, test_mask, limit=args.max_compare)

    if args.camera:
        thr = args.threshold or auto_threshold(model, test_dists)
        print(f"Unknown-face threshold: {thr:.1f} (change with --threshold)")
        run_camera(model, names, thr)

    if args.match:
        img = cv2.imread(args.match)
        if img is None:
            raise SystemExit(f"Could not read {args.match}")
        v = vectorize([prepare(img, args.detect)])
        p, d = model.predict(v)
        print(f"{args.match} -> {names[p[0]]} (distance {d[0]:.1f}; smaller = closer)")


if __name__ == "__main__":
    main()