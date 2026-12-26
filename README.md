# 🔬 VisionLab

An interactive Computer Vision playground built with **Streamlit** and **OpenCV**.
Upload any image and apply background removal, denoising, enhancement, edge detection,
or segmentation — all computed locally, no external APIs.

---

## Features

| Module | Algorithms |
|--------|-----------|
| **Background Removal** | GrabCut (OpenCV) — extensible to U²-Net / MODNet |
| **Denoising** | Gaussian blur, Median filter, Bilateral filter, Bayesian Wiener (Gaussian noise model) |
| **Enhancement** | Brightness/Contrast, Unsharp masking, Grayscale, Histogram Equalisation, CLAHE |
| **Edge Detection** | Canny, Sobel, Laplacian |
| **Segmentation** | Binary threshold, Adaptive threshold, Otsu's method |
| **Comparison** | Side-by-side original vs processed + per-algorithm download buttons |

---

## Architecture

```
Browser ──► Streamlit (app.py)
                │
                ├── Upload & validation
                ├── Tab: Overview          (metadata, colour histograms)
                ├── Tab: Background        (GrabCut → BGRA transparent PNG)
                ├── Tab: Denoising         (4 algorithms + parameter sliders)
                ├── Tab: Enhancement       (5 transforms)
                ├── Tab: Edge Detection    (3 operators)
                └── Tab: Segmentation      (3 threshold methods)
                         │
                         └── All calls go to pure-function OpenCV helpers
                             (no shared mutable state; session_state holds only
                              the uploaded BGR image array)
```

All processing is **synchronous and local** — no background threads, no databases,
no paid APIs.

---

## Folder Structure

```
visionlab/
├── app.py                          # Entire application (UI + CV logic)
├── requirements.txt
├── Dockerfile
├── README.md
└── .github/
    └── workflows/
        └── containerize.yml        # Build + push to GHCR on main
```

---

## Local Installation

### Prerequisites

- Python 3.11 or later
- `git` (optional, for cloning)

### 1. Create and activate a virtual environment

**macOS / Linux**
```bash
cd visionlab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

**Windows (PowerShell — run each line separately)**
```powershell
cd "D:\Projects\cv demo 1\visionlab"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

> PowerShell 5 does not support `&&`. Run each command on its own line and
> wait for it to finish before running the next one.

Streamlit opens `http://localhost:8501` automatically.

---

## Docker

### Build the image

```bash
docker build -t visionlab:latest .
```

### Run the container

```bash
docker run -p 8501:8501 visionlab:latest
```

Open `http://localhost:8501` in your browser.

### Health check

The container exposes Streamlit's built-in health endpoint at
`/_stcore/health`.  Docker polls it every 30 seconds.

```bash
curl http://localhost:8501/_stcore/health
```

---

## GHCR Publishing

The GitHub Actions workflow (`containerize.yml`) builds and pushes automatically
on every push to `main`.

To publish manually:

```bash
# 1. Authenticate
echo $GITHUB_TOKEN | docker login ghcr.io -u <your-github-username> --password-stdin

# 2. Tag
docker tag visionlab:latest ghcr.io/<your-github-username>/visionlab:latest

# 3. Push
docker push ghcr.io/<your-github-username>/visionlab:latest
```

The workflow uses `GITHUB_TOKEN` (automatically injected by Actions) with
`packages: write` permission — no additional secrets are required.

---

## Algorithm Reference & Complexity

| Algorithm | Complexity | Notes |
|-----------|-----------|-------|
| GrabCut | O(n · k · iter) | k=5 GMM components, graph-cut inner loop |
| Gaussian blur | O(n · k) | Separable 1-D passes |
| Median filter | O(n · k²) | Histogram-based impl in OpenCV |
| Bilateral filter | O(n · d²) | d = diameter; non-separable |
| Bayesian Wiener | O(n) | Patch-wise closed-form MMSE |
| Canny | O(n) | Gaussian + gradient + NMS + hysteresis |
| Sobel | O(n · k²) | Separable in practice |
| Laplacian | O(n · k²) | Second-order finite difference |
| Histogram Eq. | O(n) | CDF mapping |
| CLAHE | O(n) | Tile-wise, bilinear interpolation |
| Otsu | O(n) | Histogram sweep |
| Adaptive thresh. | O(n · B²) | B = block size |

---

## Example Screenshots

> _Add screenshots here after running the application._

```
screenshots/
├── upload_overview.png
├── background_removal.png
├── denoising_bilateral.png
├── enhancement_clahe.png
├── edges_canny.png
└── segmentation_otsu.png
```

---

## Contributing

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/my-algorithm`.
3. Keep all processing functions pure (no side effects, no `st.*` calls inside CV helpers).
4. Open a pull request against `main`.

---

## License

MIT
