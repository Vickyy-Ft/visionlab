# 🔬 VisionLab – Interactive Computer Vision Playground

An interactive Computer Vision application built using **Python, Streamlit, and OpenCV**. Upload images and experiment with background removal, image denoising, enhancement, edge detection, and segmentation through a simple browser-based interface.

All image processing operations are performed locally using OpenCV, without external APIs, cloud services, or paid AI models.

## 📌 Overview

VisionLab is designed to make Computer Vision concepts easy to understand through hands-on experimentation.

Users can upload an image, select different image processing algorithms, adjust parameters, and compare the original image with the processed output.

Whether you are learning image processing or exploring OpenCV techniques, VisionLab provides an interactive environment to experiment with real-world Computer Vision operations.

## ✨ Features

| Module | Algorithms / Techniques |
|---|---|
| Background Removal | GrabCut (OpenCV) |
| Denoising | Gaussian Blur, Median Filter, Bilateral Filter, Bayesian Wiener |
| Enhancement | Brightness & Contrast, Unsharp Masking, Grayscale, Histogram Equalization, CLAHE |
| Edge Detection | Canny, Sobel, Laplacian |
| Segmentation | Binary Threshold, Adaptive Threshold, Otsu's Method |
| Comparison | Original vs Processed Image, Individual Download Options |

### Additional Features

- Upload images directly from your device.
- View image metadata and colour histograms.
- Adjust algorithm parameters using interactive sliders.
- Compare original and processed images side by side.
- Download processed images.
- Export background-removed images as transparent PNG files.
- Perform all processing locally without external API dependencies.

---

## 🧩 Computer Vision Modules

### 1. Background Removal

Uses the **GrabCut algorithm** from OpenCV to separate foreground objects from the background.

**How it works:**
- Initializes foreground and background regions.
- Estimates colour distributions using Gaussian Mixture Models.
- Applies graph-cut optimization.
- Generates a foreground mask.
- Produces a transparent PNG image.

**Applications:** Product photography, object isolation, image editing, and background replacement.

### 2. Image Denoising

Reduces unwanted noise while preserving important image details.

| Algorithm | Description |
|---|---|
| Gaussian Blur | Smooths images using a Gaussian-weighted kernel. |
| Median Filter | Removes impulse noise using neighbourhood median values. |
| Bilateral Filter | Reduces noise while preserving image edges. |
| Bayesian Wiener | Estimates the original image using a Gaussian noise model and Bayesian MMSE estimation. |

**Applications:** Image restoration, photography, and preprocessing.

### 3. Image Enhancement

Improves image quality, sharpness, brightness, and contrast.

| Technique | Description |
|---|---|
| Brightness & Contrast | Adjusts image illumination and contrast. |
| Unsharp Masking | Improves sharpness by emphasizing image details. |
| Grayscale | Converts colour images into grayscale. |
| Histogram Equalization | Improves global image contrast. |
| CLAHE | Enhances local contrast while limiting over-amplification. |

**Applications:** Document processing, low-light image improvement, and image analysis.

### 4. Edge Detection

Identifies object boundaries and significant intensity changes.

| Algorithm | Description |
|---|---|
| Canny | Detects edges using gradient calculation and hysteresis thresholding. |
| Sobel | Calculates horizontal and vertical image gradients. |
| Laplacian | Detects rapid intensity changes using second-order derivatives. |

**Applications:** Object detection, shape analysis, and feature extraction.

### 5. Image Segmentation

Separates an image into meaningful regions using pixel intensity.

| Technique | Description |
|---|---|
| Binary Threshold | Separates pixels using a fixed threshold. |
| Adaptive Threshold | Calculates threshold values for local image regions. |
| Otsu's Method | Automatically determines an optimal threshold from the image histogram. |

**Applications:** Document scanning, object separation, and image analysis.

### 6. Image Comparison

Allows users to evaluate the results of different processing techniques.

- Original and processed image comparison.
- Individual algorithm result visualization.
- Download processed images.
- Transparent PNG export where applicable.

---

## 🏗️ Architecture

VisionLab follows a simple architecture where Streamlit handles the user interface and OpenCV performs the image processing operations.

```text
                 USER / BROWSER
                       |
                       v
              STREAMLIT APPLICATION
                     app.py
                       |
             +---------+---------+
             |                   |
             v                   v
        IMAGE UPLOAD         OVERVIEW
             |             Metadata &
             |             Histograms
             v
       PROCESSING MODULES
             |
     +-------+-------+----------+----------+
     |       |       |          |          |
     v       v       v          v          v
 Background Denoising Enhancement Edge   Segmentation
 Removal                          Detection
     |       |       |          |          |
     +-------+-------+----------+----------+
                       |
                       v
                PROCESSED IMAGE
                       |
                +------+------+
                |             |
                v             v
             COMPARE       DOWNLOAD
                |             |
                +------+------+
                       |
                       v
                  USER / BROWSER
```

### Design Principles

- Synchronous and local image processing.
- Reusable Computer Vision helper functions.
- No external APIs or paid services.
- No background processing threads.
- No database dependency.
- Session state stores only the uploaded BGR image array.
- Processing functions avoid shared mutable state.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11+ | Main programming language |
| Streamlit | Interactive web interface |
| OpenCV | Computer Vision and image processing |
| NumPy | Numerical operations and image arrays |
| Pillow | Image handling |
| Docker | Containerization |
| Git & GitHub | Version control |
| GitHub Actions | CI/CD automation |
| GitHub Container Registry | Docker image publishing |

---

## 📂 Project Structure

```text
visionlab/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
│
├── .github/
│   └── workflows/
│       └── containerize.yml
│
└── screenshots/
    ├── upload_overview.png
    ├── background_removal.png
    ├── denoising_bilateral.png
    ├── enhancement_clahe.png
    ├── edges_canny.png
    └── segmentation_otsu.png
```

| File | Description |
|---|---|
| `app.py` | Main application containing the Streamlit interface and Computer Vision logic. |
| `requirements.txt` | Required Python dependencies. |
| `Dockerfile` | Instructions for building the Docker image. |
| `containerize.yml` | GitHub Actions workflow for automated Docker publishing. |
| `README.md` | Project documentation. |
| `screenshots/` | Application screenshots. |

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.11 or later
- pip
- Git (optional)
- Docker (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/visionlab.git
```

### 2. Navigate to the Project

```bash
cd visionlab
```

### 3. Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run VisionLab

```bash
streamlit run app.py
```

Open the application in your browser:

**http://localhost:8501**

---

## 🐳 Docker Deployment

Docker makes it possible to run VisionLab in an isolated container environment.

### 1. Build the Docker Image

```bash
docker build -t visionlab:latest .
```

### 2. Run the Container

```bash
docker run -d --name visionlab -p 8501:8501 visionlab:latest
```

### 3. Access the Application

http://localhost:8501

### 4. Health Check

VisionLab uses Streamlit's built-in health endpoint:

```bash
curl http://localhost:8501/_stcore/health
```

---

## ⚙️ CI/CD – GitHub Actions

VisionLab supports automated Docker image publishing through **GitHub Actions and GitHub Container Registry (GHCR)**.

The workflow is located at:

```text
.github/workflows/containerize.yml
```

### Workflow

1. Developer pushes changes to the `main` branch.
2. GitHub Actions automatically triggers the workflow.
3. The repository is checked out.
4. Docker builds the application image.
5. GitHub authenticates using the automatically provided `GITHUB_TOKEN`.
6. The image is published to GitHub Container Registry.

### Required Permissions

```yaml
permissions:
  contents: read
  packages: write
```

No additional secrets are required when using the automatically provided GitHub Actions token with the appropriate permissions.

### Published Image Format

```text
ghcr.io/YOUR_USERNAME/visionlab:latest
```

### Pull the Image

```bash
docker pull ghcr.io/YOUR_USERNAME/visionlab:latest
```

### Run the Published Image

```bash
docker run -d -p 8501:8501 ghcr.io/YOUR_USERNAME/visionlab:latest
```

---

## 📊 Algorithm Complexity

Let:
- `n` = Number of image pixels.
- `k` = Kernel size.
- `d` = Bilateral filter diameter.
- `B` = Adaptive threshold block size.
- `iter` = Number of GrabCut iterations.

| Algorithm | Approximate Complexity |
|---|---|
| GrabCut | O(n · k · iter) |
| Gaussian Blur | O(n · k) |
| Median Filter | O(n · k²) |
| Bilateral Filter | O(n · d²) |
| Bayesian Wiener | O(n) for fixed-size patch processing |
| Canny | O(n) |
| Sobel | O(n) |
| Laplacian | O(n) |
| Histogram Equalization | O(n) |
| CLAHE | O(n) |
| Otsu's Method | O(n + L) |
| Adaptive Threshold | O(n · B²) for a direct neighbourhood implementation |

*Note: These are simplified estimates. Actual performance depends on implementation details, image dimensions, kernel sizes, and hardware.*

## 🔮 Future Enhancements

Potential improvements for future versions:

- AI-based background removal using U²-Net or MODNet.
- Object detection and recognition.
- Face detection.
- Video processing and real-time camera input.
- Batch image processing.
- Advanced image restoration.
- Additional filters and transformation techniques.
- Performance optimization for high-resolution images.

*These are planned enhancements and are not necessarily available in the current version.*

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a feature branch:

   ```bash
   git checkout -b feature/my-algorithm
   ```

3. Implement your changes.
4. Test the application.
5. Commit your changes:

   ```bash
   git add .
   git commit -m "Add new computer vision algorithm"
   ```

6. Push your branch:

   ```bash
   git push origin feature/my-algorithm
   ```

7. Open a Pull Request against the `main` branch.

### Contribution Guidelines

- Keep processing functions reusable and independent.
- Avoid Streamlit UI calls inside Computer Vision helper functions.
- Validate image inputs and algorithm parameters.
- Avoid unnecessary shared mutable state.
- Document newly introduced algorithms.
- Test changes before submitting Pull Requests.

---

## 📄 License

This project is licensed under the **MIT License**.

You are free to use, modify, and distribute this project according to the license terms.

---

## 👨‍💻 Author

**Vignesh K**

Computer Vision | Python | OpenCV | Streamlit | Docker | Cloud Computing

- GitHub: [Vickyy-Ft](https://github.com/Vickyy-Ft)
- Portfolio: [Visit Portfolio](https://portfolio-vickyy-0418.vercel.app/)

---

## ⭐ Support

If you find VisionLab useful, consider giving the repository a ⭐ on GitHub.

**VisionLab – Making Computer Vision Interactive and Accessible.**
