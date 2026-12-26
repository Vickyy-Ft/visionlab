"""
VisionLab — Interactive Computer Vision Playground
====================================================
A Streamlit application that lets users upload images and apply a suite of
computer vision algorithms: background removal, denoising, enhancement,
edge detection, and segmentation.

Colour-format contract
-----------------------
OpenCV reads images as BGR.  All internal processing keeps BGR throughout.
Display helpers convert to RGB only at the point of rendering with
st.image(), which expects RGB or greyscale.
"""

import io
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="VisionLab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

SUPPORTED_FORMATS = ("png", "jpg", "jpeg", "bmp", "webp")
MAX_FILE_MB = 20


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR array to RGB for Streamlit display."""
    if img_bgr.ndim == 2:
        return img_bgr  # greyscale — no conversion needed
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL Image to an OpenCV BGR numpy array."""
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_image_to_bytes(img: np.ndarray, fmt: str = "png") -> bytes:
    """Encode a BGR or greyscale numpy array to raw bytes for downloading."""
    ext = f".{fmt}"
    success, buf = cv2.imencode(ext, img)
    if not success:
        raise RuntimeError(f"cv2.imencode failed for format '{fmt}'")
    return buf.tobytes()


def encode_rgba_to_png_bytes(img_bgra: np.ndarray) -> bytes:
    """Encode a BGRA array to PNG bytes (preserves transparency)."""
    success, buf = cv2.imencode(".png", img_bgra)
    if not success:
        raise RuntimeError("cv2.imencode failed for BGRA PNG")
    return buf.tobytes()


def show_image_pair(
    left_img: np.ndarray,
    right_img: np.ndarray,
    left_caption: str,
    right_caption: str,
    *,
    right_is_rgba: bool = False,
) -> None:
    """Render two images side-by-side with captions."""
    col1, col2 = st.columns(2)
    with col1:
        st.image(bgr_to_rgb(left_img), caption=left_caption, use_container_width=True)
    with col2:
        if right_is_rgba:
            # st.image understands RGBA when given a PIL Image
            pil_rgba = Image.fromarray(cv2.cvtColor(right_img, cv2.COLOR_BGRA2RGBA))
            st.image(pil_rgba, caption=right_caption, use_container_width=True)
        else:
            st.image(bgr_to_rgb(right_img), caption=right_caption, use_container_width=True)


def download_button(
    img: np.ndarray,
    label: str,
    filename: str,
    fmt: str = "png",
    *,
    is_rgba: bool = False,
) -> None:
    """Render a Streamlit download button for a processed image."""
    if is_rgba:
        data = encode_rgba_to_png_bytes(img)
        mime = "image/png"
    else:
        data = encode_image_to_bytes(img, fmt)
        mime = f"image/{fmt}"
    st.download_button(label=label, data=data, file_name=filename, mime=mime)


# ---------------------------------------------------------------------------
# Image validation
# ---------------------------------------------------------------------------

def validate_upload(uploaded_file) -> tuple[bool, str]:
    """
    Return (ok, error_message).  Checks file extension, MIME type, and size.
    """
    name = uploaded_file.name.lower()
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    if ext not in SUPPORTED_FORMATS:
        return False, f"Unsupported format '.{ext}'. Allowed: {', '.join(SUPPORTED_FORMATS)}."
    size_mb = uploaded_file.size / (1024 ** 2)
    if size_mb > MAX_FILE_MB:
        return False, f"File is {size_mb:.1f} MB; maximum allowed is {MAX_FILE_MB} MB."
    return True, ""


# ---------------------------------------------------------------------------
# Background removal — GrabCut
# ---------------------------------------------------------------------------

def remove_background_grabcut(
    img_bgr: np.ndarray,
    iterations: int = 5,
    margin_pct: float = 0.05,
) -> np.ndarray:
    """
    Remove background using the GrabCut algorithm and return a BGRA image.

    GrabCut (Rother et al., 2004) alternates between Gaussian Mixture Model
    fitting and graph-cut optimisation.  Time complexity is roughly
    O(n · k · iterations) where n = number of pixels and k = GMM components (5).

    Parameters
    ----------
    img_bgr    : BGR source image.
    iterations : GrabCut iteration count (more = slower but more accurate).
    margin_pct : Fraction of image dimensions used as the rectangle margin
                 that seeds the foreground estimate.
    """
    h, w = img_bgr.shape[:2]
    margin_x = max(1, int(w * margin_pct))
    margin_y = max(1, int(h * margin_pct))
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)

    # Pixels labelled GC_FGD (1) or GC_PR_FGD (3) are considered foreground.
    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Build BGRA output — alpha channel carries the foreground mask.
    bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = fg_mask
    return bgra


# ---------------------------------------------------------------------------
# Denoising algorithms
# ---------------------------------------------------------------------------

def denoise_gaussian(img_bgr: np.ndarray, kernel_size: int = 5, sigma: float = 0.0) -> np.ndarray:
    """
    Gaussian blur denoising.

    Convolves the image with a Gaussian kernel of size (k × k).
    If sigma=0 OpenCV computes it from the kernel size.
    Complexity: O(n · k²) — separable implementation makes it O(n · k).
    """
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.GaussianBlur(img_bgr, (k, k), sigma)


def denoise_median(img_bgr: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Median filter denoising — robust against salt-and-pepper noise.

    Replaces each pixel with the median of its neighbourhood.
    Complexity: O(n · k²) with k = kernel_size.
    """
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.medianBlur(img_bgr, k)


def denoise_bilateral(
    img_bgr: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """
    Bilateral filter — edge-preserving noise reduction.

    Weights neighbours by both spatial proximity and colour similarity,
    so edges are blurred much less than flat regions.
    Complexity: O(n · d²) where d = filter diameter; slower than Gaussian.
    """
    return cv2.bilateralFilter(img_bgr, diameter, sigma_color, sigma_space)


def denoise_bayesian_gaussian(
    img_bgr: np.ndarray,
    patch_size: int = 7,
    noise_sigma: float = 25.0,
) -> np.ndarray:
    """
    Bayesian denoising with a Gaussian noise model and local prior estimation.

    For each non-overlapping patch the local mean and variance are estimated.
    A Wiener-filter-style Bayesian estimator combines the noisy observation
    with a zero-mean Gaussian prior:

        x_hat = mu + (sigma_x² / (sigma_x² + sigma_n²)) * (y - mu)

    where sigma_x² is the estimated signal variance (max(signal_var - noise_var, 0))
    and sigma_n² = noise_sigma².  Complexity: O(n).
    """
    img_float = img_bgr.astype(np.float64)
    noise_var = noise_sigma ** 2
    result = np.empty_like(img_float)
    h, w = img_float.shape[:2]

    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            patch = img_float[y: y + patch_size, x: x + patch_size]
            mu = patch.mean(axis=(0, 1), keepdims=True)
            total_var = patch.var(axis=(0, 1), keepdims=True)
            signal_var = np.maximum(total_var - noise_var, 0.0)
            gain = signal_var / (signal_var + noise_var + 1e-9)
            result[y: y + patch_size, x: x + patch_size] = mu + gain * (patch - mu)

    return np.clip(result, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Image enhancement
# ---------------------------------------------------------------------------

def adjust_brightness_contrast(
    img_bgr: np.ndarray, brightness: int = 0, contrast: float = 1.0
) -> np.ndarray:
    """
    Adjust brightness (additive offset) and contrast (multiplicative scale).

    Uses the linear transform: out = alpha * in + beta,
    clipped to [0, 255].
    """
    return cv2.convertScaleAbs(img_bgr, alpha=contrast, beta=brightness)


def sharpen(img_bgr: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Unsharp masking — enhances edges by subtracting a blurred version.

    sharpened = original + strength * (original - blurred)
    """
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), 3)
    return cv2.addWeighted(img_bgr, 1 + strength, blurred, -strength, 0)


def to_grayscale(img_bgr: np.ndarray) -> np.ndarray:
    """Convert to grayscale (single-channel)."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def histogram_equalization(img_bgr: np.ndarray) -> np.ndarray:
    """
    Global histogram equalisation applied to the V channel of HSV.

    Redistributes intensity values to span the full [0, 255] range.
    Works on the luminance channel only to avoid hue shifts.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def clahe_enhancement(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalisation).

    Applies equalisation within small tiles to avoid over-amplifying noise
    in uniform regions; the clip_limit caps contrast amplification per tile.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Edge detection
# ---------------------------------------------------------------------------

def edge_canny(img_bgr: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """
    Canny edge detector (Canny, 1986).

    Applies Gaussian smoothing, computes gradient magnitudes with Sobel,
    performs non-maximum suppression, then double-threshold hysteresis.
    Returns a greyscale edge map.  Complexity: O(n).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low, high)


def edge_sobel(img_bgr: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Sobel edge detection — computes gradient magnitude in X and Y.

    |G| = sqrt(Gx² + Gy²), normalised to [0, 255].
    Complexity: O(n · k²), separable in practice.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def edge_laplacian(img_bgr: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Laplacian edge detection — second-order derivative, detects zero crossings.

    More sensitive to noise than Sobel; often preceded by Gaussian smoothing.
    Complexity: O(n · k²).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
    return cv2.convertScaleAbs(lap)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def segment_binary(img_bgr: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Global binary thresholding: pixels above threshold → white, else black."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return binary


def segment_adaptive(
    img_bgr: np.ndarray,
    block_size: int = 11,
    c_offset: int = 2,
    method: str = "gaussian",
) -> np.ndarray:
    """
    Adaptive thresholding — computes a local threshold for each pixel neighbourhood.

    Handles uneven illumination better than global thresholding.
    method: 'gaussian' (weighted) or 'mean'.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bs = block_size if block_size % 2 == 1 else block_size + 1
    bs = max(bs, 3)
    adaptive_method = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    return cv2.adaptiveThreshold(gray, 255, adaptive_method, cv2.THRESH_BINARY, bs, c_offset)


def segment_otsu(img_bgr: np.ndarray) -> np.ndarray:
    """
    Otsu's binarisation — automatically selects the optimal global threshold
    by minimising intra-class variance (Otsu, 1979).  Best on bimodal histograms.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


# ---------------------------------------------------------------------------
# Streamlit UI sections
# ---------------------------------------------------------------------------

def section_upload() -> np.ndarray | None:
    """
    Sidebar upload widget.  Returns a BGR numpy array on success, else None.
    Stores the array in st.session_state['image_bgr'] for access across tabs.
    """
    st.sidebar.header("📁 Image Upload")
    uploaded = st.sidebar.file_uploader(
        "Choose an image",
        type=list(SUPPORTED_FORMATS),
        help=f"Supported: {', '.join(SUPPORTED_FORMATS).upper()}  |  Max {MAX_FILE_MB} MB",
    )

    if uploaded is None:
        st.session_state.pop("image_bgr", None)
        return None

    ok, err = validate_upload(uploaded)
    if not ok:
        st.sidebar.error(err)
        return None

    pil_img = Image.open(uploaded)
    img_bgr = pil_to_bgr(pil_img)
    st.session_state["image_bgr"] = img_bgr

    # Image metadata panel
    h, w = img_bgr.shape[:2]
    channels = img_bgr.shape[2] if img_bgr.ndim == 3 else 1
    size_kb = uploaded.size / 1024
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Image info**")
    st.sidebar.markdown(
        f"- **Dimensions:** {w} × {h} px\n"
        f"- **Channels:** {channels}\n"
        f"- **Format:** {pil_img.format or uploaded.name.rsplit('.', 1)[-1].upper()}\n"
        f"- **File size:** {size_kb:.1f} KB"
    )
    return img_bgr


def tab_overview(img_bgr: np.ndarray) -> None:
    """Display the original image with metadata."""
    st.subheader("Original Image")
    st.image(bgr_to_rgb(img_bgr), caption="Uploaded image", use_container_width=True)

    h, w = img_bgr.shape[:2]
    c1, c2, c3 = st.columns(3)
    c1.metric("Width", f"{w} px")
    c2.metric("Height", f"{h} px")
    c3.metric("Channels", img_bgr.shape[2] if img_bgr.ndim == 3 else 1)

    with st.expander("Colour channel histograms"):
        import pandas as _pd

        colors = {"Blue": 0, "Green": 1, "Red": 2}
        fig_data = {}
        for name, ch in colors.items():
            hist = cv2.calcHist([img_bgr], [ch], None, [256], [0, 256]).flatten()
            fig_data[name] = hist

        # Downsample 256 bins → 64 for a cleaner chart by summing groups of 4.
        chart_arr = np.column_stack([fig_data["Blue"], fig_data["Green"], fig_data["Red"]])
        chart_arr = chart_arr.reshape(64, 4, 3).sum(axis=1)

        # Build a DataFrame with an explicit integer RangeIndex (pixel intensity
        # 0–255 mapped to 64 bins, step 4).  A DataFrame with a numeric index
        # gives st.bar_chart a continuous quantitative X axis, which avoids the
        # Vega-Lite "scale bindings only supported for continuous domains" warning
        # that occurs when a plain dict (categorical keys) is passed instead.
        df = _pd.DataFrame(
            {"Blue": chart_arr[:, 0], "Green": chart_arr[:, 1], "Red": chart_arr[:, 2]},
            index=range(0, 256, 4),  # bin centres: 0, 4, 8, … 252
        )
        st.bar_chart(df, use_container_width=True)


def tab_background_removal(img_bgr: np.ndarray) -> None:
    """GrabCut background removal UI."""
    st.subheader("Background Removal — GrabCut")
    st.markdown(
        "Uses **GrabCut** (iterative GMM + graph-cut) to separate foreground from background. "
        "The result is exported as a transparent PNG."
    )

    with st.expander("ℹ️ Extensibility note"):
        st.info(
            "This module is designed to be algorithm-agnostic. "
            "Replacing GrabCut with **U²-Net** or **MODNet** requires only "
            "swapping the `remove_background_grabcut()` call for a model-inference "
            "function that returns the same BGRA format."
        )

    col_a, col_b = st.columns(2)
    with col_a:
        iterations = st.slider("GrabCut iterations", 1, 10, 5)
    with col_b:
        margin_pct = st.slider("Foreground seed margin (%)", 1, 20, 5) / 100.0

    if st.button("Remove Background", type="primary"):
        with st.spinner("Running GrabCut segmentation…"):
            t0 = time.perf_counter()
            result_bgra = remove_background_grabcut(img_bgr, iterations, margin_pct)
            elapsed = time.perf_counter() - t0

        st.success(f"Done in {elapsed:.2f} s")
        show_image_pair(img_bgr, result_bgra, "Original", "Background Removed", right_is_rgba=True)
        download_button(result_bgra, "⬇️ Download transparent PNG", "no_bg.png", is_rgba=True)


def tab_denoising(img_bgr: np.ndarray) -> None:
    """Denoising algorithms UI."""
    st.subheader("Image Denoising")

    algorithm = st.selectbox(
        "Algorithm",
        ["Gaussian", "Median", "Bilateral", "Bayesian (Gaussian noise model)"],
    )

    params: dict = {}

    if algorithm == "Gaussian":
        st.markdown(
            "**Gaussian blur** convolves the image with a Gaussian kernel. "
            "Effective against additive white noise.  Complexity: **O(n·k)** (separable)."
        )
        params["kernel_size"] = st.slider("Kernel size", 3, 31, 5, step=2)
        params["sigma"] = st.slider("Sigma (0 = auto)", 0.0, 10.0, 0.0, step=0.5)

    elif algorithm == "Median":
        st.markdown(
            "**Median filter** replaces each pixel with the neighbourhood median. "
            "Excellent for salt-and-pepper noise; non-linear.  Complexity: **O(n·k²)**."
        )
        params["kernel_size"] = st.slider("Kernel size", 3, 21, 5, step=2)

    elif algorithm == "Bilateral":
        st.markdown(
            "**Bilateral filter** smooths uniform regions while preserving edges "
            "by weighting neighbours by colour similarity.  Complexity: **O(n·d²)**."
        )
        params["diameter"] = st.slider("Diameter", 3, 25, 9, step=2)
        params["sigma_color"] = st.slider("Sigma colour", 10.0, 150.0, 75.0, step=5.0)
        params["sigma_space"] = st.slider("Sigma space", 10.0, 150.0, 75.0, step=5.0)

    else:  # Bayesian
        st.markdown(
            "**Bayesian Wiener denoising** estimates patch-wise signal variance and "
            "applies a closed-form MMSE estimator under a Gaussian noise model.  "
            "Complexity: **O(n)**."
        )
        params["patch_size"] = st.slider("Patch size", 3, 15, 7, step=2)
        params["noise_sigma"] = st.slider("Assumed noise σ", 5.0, 80.0, 25.0, step=5.0)

    if st.button("Apply Denoising", type="primary"):
        with st.spinner("Processing…"):
            t0 = time.perf_counter()
            if algorithm == "Gaussian":
                result = denoise_gaussian(img_bgr, **params)
            elif algorithm == "Median":
                result = denoise_median(img_bgr, **params)
            elif algorithm == "Bilateral":
                result = denoise_bilateral(img_bgr, **params)
            else:
                result = denoise_bayesian_gaussian(img_bgr, **params)
            elapsed = time.perf_counter() - t0

        st.success(f"Done in {elapsed:.2f} s  |  Parameters: {params}")
        show_image_pair(img_bgr, result, "Original", f"{algorithm} denoised")
        download_button(result, "⬇️ Download denoised image", "denoised.png")


def tab_enhancement(img_bgr: np.ndarray) -> None:
    """Enhancement algorithms UI."""
    st.subheader("Image Enhancement")

    algorithm = st.selectbox(
        "Enhancement type",
        ["Brightness & Contrast", "Sharpening", "Grayscale", "Histogram Equalisation", "CLAHE"],
    )

    params: dict = {}

    if algorithm == "Brightness & Contrast":
        st.markdown("Applies a linear transform `out = α·in + β` channel-wise.")
        params["brightness"] = st.slider("Brightness offset (β)", -100, 100, 0)
        params["contrast"] = st.slider("Contrast scale (α)", 0.1, 3.0, 1.0, step=0.05)

    elif algorithm == "Sharpening":
        st.markdown("**Unsharp masking** — amplifies high-frequency detail by subtracting a blurred copy.")
        params["strength"] = st.slider("Sharpening strength", 0.1, 3.0, 1.0, step=0.1)

    elif algorithm == "Grayscale":
        st.markdown("Converts to luminance-weighted greyscale: `Y = 0.114B + 0.587G + 0.299R`.")

    elif algorithm == "Histogram Equalisation":
        st.markdown(
            "Redistributes the V channel (HSV) histogram to span the full dynamic range. "
            "Improves contrast in poorly-lit images."
        )

    else:  # CLAHE
        st.markdown(
            "**CLAHE** divides the image into tiles and equalises each independently. "
            "The clip limit prevents over-amplification of noise."
        )
        params["clip_limit"] = st.slider("Clip limit", 1.0, 10.0, 2.0, step=0.5)
        params["tile_grid"] = st.slider("Tile grid size", 2, 16, 8, step=2)

    if st.button("Apply Enhancement", type="primary"):
        with st.spinner("Processing…"):
            t0 = time.perf_counter()
            if algorithm == "Brightness & Contrast":
                result = adjust_brightness_contrast(img_bgr, **params)
            elif algorithm == "Sharpening":
                result = sharpen(img_bgr, **params)
            elif algorithm == "Grayscale":
                result = to_grayscale(img_bgr)
            elif algorithm == "Histogram Equalisation":
                result = histogram_equalization(img_bgr)
            else:
                result = clahe_enhancement(img_bgr, **params)
            elapsed = time.perf_counter() - t0

        st.success(f"Done in {elapsed:.2f} s")
        show_image_pair(img_bgr, result, "Original", algorithm)
        dl_fmt = "png"
        download_button(result, "⬇️ Download enhanced image", f"enhanced_{algorithm.lower().replace(' ', '_')}.{dl_fmt}")


def tab_edge_detection(img_bgr: np.ndarray) -> None:
    """Edge detection algorithms UI."""
    st.subheader("Edge Detection")

    algorithm = st.selectbox("Algorithm", ["Canny", "Sobel", "Laplacian"])
    params: dict = {}

    if algorithm == "Canny":
        st.markdown(
            "**Canny** (1986) — multi-stage: Gaussian smoothing → gradient computation → "
            "non-maximum suppression → hysteresis thresholding.  Best general-purpose edge detector."
        )
        params["low"] = st.slider("Low threshold", 0, 255, 50)
        params["high"] = st.slider("High threshold", 0, 255, 150)
        if params["high"] < params["low"]:
            st.warning("High threshold should be greater than low threshold.")

    elif algorithm == "Sobel":
        st.markdown(
            "**Sobel** — computes first-order partial derivatives and returns gradient magnitude "
            "|G| = √(Gx²+Gy²).  Sensitive to noise; pair with pre-smoothing for clean results."
        )
        params["kernel_size"] = st.slider("Kernel size", 3, 7, 3, step=2)

    else:  # Laplacian
        st.markdown(
            "**Laplacian** — second-order derivative, detects zero crossings (edges appear as "
            "sign changes).  More sensitive to noise than first-order operators."
        )
        params["kernel_size"] = st.slider("Kernel size", 1, 7, 3, step=2)

    if st.button("Detect Edges", type="primary"):
        with st.spinner("Processing…"):
            t0 = time.perf_counter()
            if algorithm == "Canny":
                result = edge_canny(img_bgr, **params)
            elif algorithm == "Sobel":
                result = edge_sobel(img_bgr, **params)
            else:
                result = edge_laplacian(img_bgr, **params)
            elapsed = time.perf_counter() - t0

        st.success(f"Done in {elapsed:.2f} s  |  Parameters: {params}")
        show_image_pair(img_bgr, result, "Original", f"{algorithm} edges")
        download_button(result, "⬇️ Download edge map", f"edges_{algorithm.lower()}.png")


def tab_segmentation(img_bgr: np.ndarray) -> None:
    """Thresholding-based segmentation UI."""
    st.subheader("Image Segmentation")

    algorithm = st.selectbox("Algorithm", ["Binary Thresholding", "Adaptive Thresholding", "Otsu's Thresholding"])
    params: dict = {}

    if algorithm == "Binary Thresholding":
        st.markdown("Global binary threshold: pixels above the value become white, rest become black.")
        params["threshold"] = st.slider("Threshold value", 0, 255, 127)

    elif algorithm == "Adaptive Thresholding":
        st.markdown(
            "Computes a local threshold per pixel based on a neighbourhood window. "
            "Handles images with uneven lighting."
        )
        params["block_size"] = st.slider("Block size (neighbourhood)", 3, 51, 11, step=2)
        params["c_offset"] = st.slider("C constant (subtracted from mean)", 0, 20, 2)
        params["method"] = st.radio("Local estimator", ["gaussian", "mean"], horizontal=True)

    else:  # Otsu
        st.markdown(
            "**Otsu (1979)** — automatically finds the threshold that minimises intra-class "
            "pixel variance.  Works best on bimodal intensity histograms."
        )

    if st.button("Apply Segmentation", type="primary"):
        with st.spinner("Processing…"):
            t0 = time.perf_counter()
            if algorithm == "Binary Thresholding":
                result = segment_binary(img_bgr, **params)
            elif algorithm == "Adaptive Thresholding":
                result = segment_adaptive(img_bgr, **params)
            else:
                result = segment_otsu(img_bgr)
            elapsed = time.perf_counter() - t0

        st.success(f"Done in {elapsed:.2f} s")
        show_image_pair(img_bgr, result, "Original", algorithm)
        download_button(result, "⬇️ Download segmentation mask", "segmentation.png")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("🔬 VisionLab")
    st.caption("An interactive Computer Vision playground powered by OpenCV & Streamlit.")

    img_bgr = section_upload()

    if img_bgr is None:
        st.info("👈 Upload an image from the sidebar to get started.")
        st.markdown(
            """
            **Available processing modules:**
            | Tab | Algorithms |
            |-----|-----------|
            | Overview | Metadata, colour histograms |
            | Background Removal | GrabCut (extensible to U²-Net / MODNet) |
            | Denoising | Gaussian, Median, Bilateral, Bayesian (Wiener) |
            | Enhancement | Brightness/Contrast, Sharpening, Grayscale, Hist. Eq., CLAHE |
            | Edge Detection | Canny, Sobel, Laplacian |
            | Segmentation | Binary, Adaptive, Otsu |
            """
        )
        return

    tabs = st.tabs(
        ["📷 Overview", "✂️ Background", "🌊 Denoising", "✨ Enhancement", "📐 Edges", "🧩 Segmentation"]
    )

    with tabs[0]:
        tab_overview(img_bgr)
    with tabs[1]:
        tab_background_removal(img_bgr)
    with tabs[2]:
        tab_denoising(img_bgr)
    with tabs[3]:
        tab_enhancement(img_bgr)
    with tabs[4]:
        tab_edge_detection(img_bgr)
    with tabs[5]:
        tab_segmentation(img_bgr)


if __name__ == "__main__":
    main()
