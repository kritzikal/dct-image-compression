"""
DCT Image Compression Demo
===========================
A Streamlit application demonstrating image compression via the
Discrete Cosine Transform (DCT), mirroring the core logic of the
JPEG standard.

Sections:
  1. Image Loading & Preprocessing
  2. DCT Logic (block-wise transform, quantisation, coefficient truncation)
  3. Metrics (PSNR, compression ratio)
  4. GUI / Interaction (Streamlit)

Run with:  streamlit run app.py
"""

import io

import numpy as np
import streamlit as st
from PIL import Image
from scipy.fftpack import dctn, idctn
import matplotlib.pyplot as plt

# ============================================================================
# 1. IMAGE LOADING & PREPROCESSING
# ============================================================================

def load_and_prepare(uploaded_file) -> np.ndarray:
    """Load an image file and convert it to an 8-bit greyscale numpy array.

    The image dimensions are trimmed so that both width and height are
    exact multiples of 8 — a requirement for block-wise DCT processing.
    """
    img = Image.open(uploaded_file).convert("L")  # greyscale
    arr = np.array(img, dtype=np.float64)

    # Trim to multiples of 8
    h, w = arr.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    return arr[:h8, :w8]


def split_into_blocks(image: np.ndarray, block_size: int = 8):
    """Yield every non-overlapping 8x8 block and its (row, col) origin."""
    h, w = image.shape
    for r in range(0, h, block_size):
        for c in range(0, w, block_size):
            yield (r, c), image[r : r + block_size, c : c + block_size]


def assemble_from_blocks(blocks: dict, shape: tuple, block_size: int = 8):
    """Reconstruct a full image from a dictionary of {(r,c): block}."""
    out = np.zeros(shape, dtype=np.float64)
    for (r, c), block in blocks.items():
        out[r : r + block_size, c : c + block_size] = block
    return out


# ============================================================================
# 2. DCT LOGIC
# ============================================================================

# --- Standard JPEG luminance quantisation table (ITU-T T.81, Annex K) ------
JPEG_LUMINANCE_Q = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def _zigzag_indices(n: int = 8):
    """Return a list of (row, col) tuples in zig-zag scan order for an nxn block.

    Zig-zag ordering arranges DCT coefficients from low frequency (top-left)
    to high frequency (bottom-right), which is how JPEG orders them before
    entropy coding.
    """
    indices = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            # Even diagonals: move downward
            for i in range(min(s, n - 1), max(0, s - n + 1) - 1, -1):
                indices.append((i, s - i))
        else:
            # Odd diagonals: move upward
            for i in range(max(0, s - n + 1), min(s, n - 1) + 1):
                indices.append((i, s - i))
    return indices


ZIGZAG_ORDER = _zigzag_indices(8)


def forward_dct_block(block: np.ndarray) -> np.ndarray:
    """Apply the 2D type-II DCT to a single 8x8 block.

    Before transforming, the pixel values are level-shifted by subtracting
    128 so that they are centred around zero — exactly as JPEG does.

    The 2D DCT is separable: it equals a 1D DCT along columns followed by
    a 1D DCT along rows.  scipy.fftpack.dctn handles this efficiently.
    """
    shifted = block - 128.0
    return dctn(shifted, type=2, norm="ortho")


def inverse_dct_block(coeffs: np.ndarray) -> np.ndarray:
    """Reconstruct an 8x8 pixel block from its DCT coefficients."""
    spatial = idctn(coeffs, type=2, norm="ortho")
    return spatial + 128.0


def quantise_block(dct_block: np.ndarray, q_table: np.ndarray) -> np.ndarray:
    """Quantise DCT coefficients by dividing element-wise and rounding."""
    return np.round(dct_block / q_table)


def dequantise_block(quantised: np.ndarray, q_table: np.ndarray) -> np.ndarray:
    """Recover approximate DCT coefficients by multiplying back."""
    return quantised * q_table


def truncate_coefficients(dct_block: np.ndarray, keep_n: int) -> np.ndarray:
    """Zero out all but the first *keep_n* coefficients in zig-zag order.

    The zig-zag scan visits coefficients from lowest to highest frequency.
    Keeping only the first N means retaining low-frequency information
    (smooth gradients, large shapes) and discarding fine detail.
    """
    mask = np.zeros_like(dct_block)
    for idx in range(min(keep_n, 64)):
        r, c = ZIGZAG_ORDER[idx]
        mask[r, c] = 1.0
    return dct_block * mask


def scaled_quantisation_table(quality: int) -> np.ndarray:
    """Return a scaled version of the JPEG luminance quantisation table.

    *quality* ranges from 1 (worst, heaviest quantisation) to 100 (best,
    near-lossless).  The scaling formula matches the Independent JPEG
    Group's convention:
      - quality < 50  => scale = 5000 / quality
      - quality >= 50 => scale = 200 - 2 * quality
    A scale of 100 means "use the table as-is"; lower scale = finer
    quantisation steps = higher quality.
    """
    quality = np.clip(quality, 1, 100)
    if quality < 50:
        scale = 5000.0 / quality
    else:
        scale = 200.0 - 2.0 * quality

    q = np.floor((JPEG_LUMINANCE_Q * scale + 50.0) / 100.0)
    q = np.clip(q, 1, 255)  # every entry must be at least 1
    return q


# --- Full-image pipeline ---------------------------------------------------

def compress_image(
    image: np.ndarray,
    quality: int = 50,
    keep_n: int = 64,
) -> np.ndarray:
    """Run the full block-wise DCT compression/decompression pipeline.

    Parameters
    ----------
    image : 2D float array (greyscale, values 0-255)
    quality : int 1-100, controls quantisation table scaling
    keep_n : int 1-64, how many zig-zag coefficients to retain per block

    Returns
    -------
    reconstructed : 2D float array, same shape as input
    """
    q_table = scaled_quantisation_table(quality)
    reconstructed_blocks = {}

    for origin, block in split_into_blocks(image):
        dct_coeffs = forward_dct_block(block)
        dct_coeffs = truncate_coefficients(dct_coeffs, keep_n)
        quantised = quantise_block(dct_coeffs, q_table)
        dequantised = dequantise_block(quantised, q_table)
        recon = inverse_dct_block(dequantised)
        reconstructed_blocks[origin] = recon

    recon_image = assemble_from_blocks(reconstructed_blocks, image.shape)
    return np.clip(recon_image, 0, 255)


# ============================================================================
# 3. METRICS
# ============================================================================

def compute_psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio in decibels.

    PSNR = 10 * log10(MAX^2 / MSE)

    where MAX = 255 for 8-bit images.  Higher is better; infinity means
    the images are identical.
    """
    mse = np.mean((original - reconstructed) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(255.0**2 / mse)


def estimate_compression_ratio(
    image: np.ndarray, quality: int, keep_n: int
) -> float:
    """Estimate the compression ratio achieved by quantisation + truncation.

    We count the number of non-zero quantised coefficients across all
    blocks as a proxy for the data that an entropy coder would need to
    store, and compare that against the total pixel count.

    This is a simplified estimate — real JPEG also uses Huffman/arithmetic
    coding — but it conveys the right intuition.
    """
    q_table = scaled_quantisation_table(quality)
    total_pixels = image.size
    non_zero_coeffs = 0

    for _, block in split_into_blocks(image):
        dct_coeffs = forward_dct_block(block)
        dct_coeffs = truncate_coefficients(dct_coeffs, keep_n)
        quantised = quantise_block(dct_coeffs, q_table)
        non_zero_coeffs += np.count_nonzero(quantised)

    if non_zero_coeffs == 0:
        return float("inf")
    return total_pixels / non_zero_coeffs


# ============================================================================
# 4. GUI / INTERACTION  (Streamlit)
# ============================================================================

def create_error_heatmap(original: np.ndarray, reconstructed: np.ndarray):
    """Create a matplotlib figure showing the absolute error as a heatmap."""
    error = np.abs(original - reconstructed)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(error, cmap="hot", vmin=0, vmax=64)
    ax.set_title("Absolute Error Residual")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pixel difference")
    fig.tight_layout()
    return fig


def create_sample_image() -> np.ndarray:
    """Generate a simple synthetic test image (gradient + shapes)."""
    img = np.zeros((256, 256), dtype=np.float64)

    # Horizontal gradient
    for c in range(256):
        img[:, c] = c

    # Add some geometric shapes for frequency content
    # Circle
    y, x = np.ogrid[:256, :256]
    mask = (x - 128) ** 2 + (y - 128) ** 2 < 50**2
    img[mask] = 240

    # Rectangle
    img[30:70, 30:100] = 200

    # Diagonal lines
    for i in range(0, 256, 16):
        for t in range(min(256 - i, 256)):
            if i + t < 256 and t < 256:
                img[i + t, t] = 20

    return img


def main():
    st.set_page_config(
        page_title="DCT Image Compression Demo",
        layout="wide",
    )

    st.title("DCT Image Compression Demo")
    st.markdown(
        "Explore how the **Discrete Cosine Transform** powers JPEG-style "
        "image compression. Adjust the controls to see the trade-off between "
        "visual fidelity and data retention."
    )

    # ---- Sidebar: explanation of DC vs AC coefficients ---------------------
    with st.sidebar:
        st.header("Understanding DCT Coefficients")
        st.markdown(
            r"""
**DC vs AC Coefficients — A Beginner's Guide**

When we apply the 2D DCT to an 8$\times$8 block of pixels, we obtain
a grid of 64 **frequency coefficients**. Each one tells us how much of
a particular spatial pattern (a "basis function") is present in that
block.

---

**The DC coefficient** is the single value at position (0, 0) — the
top-left corner. It represents the **average brightness** of the
entire block.

- "DC" stands for *Direct Current*, borrowed from electrical
  engineering where it describes a constant, non-oscillating signal.
- If every pixel in the block had the same intensity, the DC
  coefficient alone would perfectly describe it; all other
  coefficients would be zero.
- It is typically the **largest** coefficient in magnitude, which is
  why JPEG treats it specially (encoding it as a difference from the
  previous block's DC value).

---

**The AC coefficients** are the remaining 63 values. They capture
progressively finer **spatial detail**:

- "AC" stands for *Alternating Current* — signals that oscillate.
- Low-frequency AC coefficients (near the top-left) describe gentle
  gradients and broad edges.
- High-frequency AC coefficients (near the bottom-right) describe
  sharp edges, texture, and noise.
- The zig-zag scan orders them from low to high frequency so that,
  after quantisation, the trailing high-frequency zeroes can be
  efficiently run-length encoded.

---

**Why this matters for compression:**
Human vision is far more sensitive to smooth, low-frequency
information (DC and nearby AC) than to fine high-frequency detail.
JPEG exploits this by **quantising high-frequency coefficients more
aggressively** — the eye barely notices their loss, yet the file size
drops dramatically.
            """
        )

    # ---- Image source ------------------------------------------------------
    st.subheader("1. Load an Image")
    source = st.radio(
        "Image source:",
        ["Upload your own", "Use built-in test image"],
        horizontal=True,
    )

    image = None
    if source == "Upload your own":
        uploaded = st.file_uploader(
            "Choose an image (PNG, JPG, BMP, TIFF)",
            type=["png", "jpg", "jpeg", "bmp", "tiff"],
        )
        if uploaded is not None:
            image = load_and_prepare(uploaded)
    else:
        image = create_sample_image()

    if image is None:
        st.info("Upload an image or select the built-in test image to begin.")
        return

    st.caption(
        f"Working image: {image.shape[1]}x{image.shape[0]} pixels "
        f"(trimmed to multiples of 8)"
    )

    # ---- Compression controls ----------------------------------------------
    st.subheader("2. Compression Controls")

    col_q, col_k = st.columns(2)
    with col_q:
        quality = st.slider(
            "Quantisation quality (1 = heaviest, 100 = lightest)",
            min_value=1,
            max_value=100,
            value=50,
            help=(
                "Scales the JPEG luminance quantisation table. Lower values "
                "quantise more aggressively, discarding more information."
            ),
        )
    with col_k:
        keep_n = st.slider(
            "Coefficients to keep per block (zig-zag order)",
            min_value=1,
            max_value=64,
            value=64,
            help=(
                "Retain only the first N coefficients in zig-zag scan order. "
                "The zig-zag visits low-frequency coefficients first, so "
                "reducing N discards high-frequency detail."
            ),
        )

    # Show the scaled quantisation table
    with st.expander("View scaled quantisation table"):
        q_table = scaled_quantisation_table(quality)
        st.dataframe(
            q_table.astype(int),
            use_container_width=True,
        )

    # ---- Run compression ---------------------------------------------------
    reconstructed = compress_image(image, quality=quality, keep_n=keep_n)

    # ---- Metrics -----------------------------------------------------------
    psnr = compute_psnr(image, reconstructed)
    ratio = estimate_compression_ratio(image, quality, keep_n)

    st.subheader("3. Results")

    m1, m2 = st.columns(2)
    m1.metric("PSNR", f"{psnr:.2f} dB" if psnr != float("inf") else "Inf (identical)")
    m2.metric("Est. Compression Ratio", f"{ratio:.1f}:1")

    # ---- Visual comparison -------------------------------------------------
    col_orig, col_recon, col_err = st.columns(3)

    with col_orig:
        st.image(
            image.astype(np.uint8),
            caption="Original (greyscale)",
            use_container_width=True,
        )
    with col_recon:
        st.image(
            reconstructed.astype(np.uint8),
            caption="Reconstructed",
            use_container_width=True,
        )
    with col_err:
        fig = create_error_heatmap(image, reconstructed)
        st.pyplot(fig)
        plt.close(fig)

    # ---- Single-block inspector --------------------------------------------
    st.subheader("4. Single Block Inspector")
    st.markdown(
        "Select a block to inspect its DCT coefficients before and after "
        "quantisation."
    )

    max_block_row = (image.shape[0] // 8) - 1
    max_block_col = (image.shape[1] // 8) - 1

    bc1, bc2 = st.columns(2)
    with bc1:
        block_row = st.number_input(
            "Block row", min_value=0, max_value=max_block_row, value=0
        )
    with bc2:
        block_col = st.number_input(
            "Block column", min_value=0, max_value=max_block_col, value=0
        )

    r0 = int(block_row) * 8
    c0 = int(block_col) * 8
    block = image[r0 : r0 + 8, c0 : c0 + 8]

    dct_raw = forward_dct_block(block)
    dct_trunc = truncate_coefficients(dct_raw, keep_n)
    q_table = scaled_quantisation_table(quality)
    dct_quantised = quantise_block(dct_trunc, q_table)

    ins1, ins2, ins3 = st.columns(3)
    with ins1:
        st.markdown("**Original pixels**")
        st.dataframe(block.astype(int), use_container_width=True)
    with ins2:
        st.markdown("**DCT coefficients (truncated)**")
        st.dataframe(
            np.round(dct_trunc, 1),
            use_container_width=True,
        )
    with ins3:
        st.markdown("**After quantisation**")
        st.dataframe(
            dct_quantised.astype(int),
            use_container_width=True,
        )

    dc_val = dct_raw[0, 0]
    st.caption(
        f"DC coefficient (average brightness proxy): **{dc_val:.1f}** | "
        f"Non-zero AC coefficients after processing: "
        f"**{np.count_nonzero(dct_quantised) - (1 if dct_quantised[0,0] != 0 else 0)}** / 63"
    )


if __name__ == "__main__":
    main()
