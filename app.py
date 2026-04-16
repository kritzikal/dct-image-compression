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


def psnr_quality_label(psnr: float) -> str:
    """Return a plain-language interpretation of a PSNR value."""
    if psnr == float("inf"):
        return "Perfect — identical to original"
    if psnr >= 40:
        return "Excellent — virtually indistinguishable"
    if psnr >= 30:
        return "Good — minor artefacts if you look closely"
    if psnr >= 25:
        return "Fair — noticeable quality loss"
    if psnr >= 20:
        return "Poor — clearly degraded"
    return "Very poor — heavy distortion"


def create_block_visualisation(
    original_block: np.ndarray,
    dct_coeffs: np.ndarray,
    quantised: np.ndarray,
    reconstructed_block: np.ndarray,
):
    """Create a 4-panel figure showing the compression pipeline for one block."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

    axes[0].imshow(original_block, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original pixels", fontsize=10)

    # Log-scale magnitude for DCT visualisation (DC is huge, AC are tiny)
    dct_vis = np.log1p(np.abs(dct_coeffs))
    axes[1].imshow(dct_vis, cmap="inferno")
    axes[1].set_title("DCT coefficients\n(log magnitude)", fontsize=10)

    q_vis = np.log1p(np.abs(quantised))
    axes[2].imshow(q_vis, cmap="inferno")
    axes[2].set_title("After quantisation\n(log magnitude)", fontsize=10)

    axes[3].imshow(reconstructed_block, cmap="gray", vmin=0, vmax=255)
    axes[3].set_title("Reconstructed", fontsize=10)

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    return fig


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

    # ---- Sidebar -----------------------------------------------------------
    with st.sidebar:
        # --- Quick-start guide ----------------------------------------------
        st.header("Quick Start")
        st.markdown(
            """
1. **Load an image** (or use the built-in test image).
2. **Drag the sliders** to compress it.
3. **Watch the results** update in real time.

**Try this first:** set *Quality* to 5 and *Coefficients*
to 10 — you'll see dramatic blocking artefacts. Then slowly
increase both to see the image recover.
            """
        )

        st.divider()

        # --- How it works ---------------------------------------------------
        st.header("How JPEG Compression Works")
        st.markdown(
            """
JPEG compression follows a simple pipeline:

**Split** the image into tiny 8x8 pixel blocks.

**Transform** each block with the DCT — this converts pixel
brightness values into *frequency* values (smooth patterns vs
fine detail).

**Quantise** — divide each frequency value by a number from a
table and round. This is where information is *permanently
lost*. Large divisors in the table = more rounding = more loss.

**Discard** — after rounding, many high-frequency values become
zero. These zeroes compress extremely well.

**Reconstruct** — multiply back and apply the inverse DCT to
recover an *approximate* image.

The two sliders on this page control steps 3 and 4:
- **Quality** controls how aggressively we quantise.
- **Coefficients to keep** controls how many frequency
  components we retain.
            """
        )

        st.divider()

        # --- DC vs AC explanation -------------------------------------------
        st.header("DC vs AC Coefficients")
        st.markdown(
            r"""
Each 8x8 block produces 64 frequency coefficients:

**DC coefficient** (position 0,0) = the **average brightness**
of the block. Think of it as the block's base colour. "DC"
comes from *Direct Current* — a constant, non-changing signal.

**AC coefficients** (the other 63) = **detail and texture**.
Low-frequency AC = gentle gradients; high-frequency AC = sharp
edges and fine patterns. "AC" comes from *Alternating Current*
— signals that oscillate.

**Why this matters:** your eyes are very sensitive to average
brightness but much less sensitive to fine texture. JPEG
exploits this — it keeps the DC value precise but rounds the
high-frequency AC values aggressively. You barely notice the
lost detail, but the file shrinks dramatically.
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

    # Presets
    st.markdown("**Presets** — try these to see the range of compression:")
    preset_cols = st.columns(5)
    presets = [
        ("Near-lossless", 95, 64),
        ("High quality", 75, 50),
        ("Medium", 50, 30),
        ("Low quality", 20, 15),
        ("Extreme", 5, 5),
    ]
    for col, (label, q_val, k_val) in zip(preset_cols, presets):
        if col.button(label, use_container_width=True):
            st.session_state["quality_slider"] = q_val
            st.session_state["keep_n_slider"] = k_val
            st.rerun()

    col_q, col_k = st.columns(2)
    with col_q:
        quality = st.slider(
            "Quality — how precisely to store each frequency value",
            min_value=1,
            max_value=100,
            value=50,
            key="quality_slider",
            help=(
                "Controls the quantisation step sizes. At 100, values are "
                "barely rounded (near-lossless). At 1, values are rounded "
                "very coarsely — small file but heavy artefacts."
            ),
        )
    with col_k:
        keep_n = st.slider(
            "Coefficients to keep — how much detail to retain",
            min_value=1,
            max_value=64,
            value=64,
            key="keep_n_slider",
            help=(
                "Each 8x8 block has 64 frequency coefficients, ordered from "
                "low frequency (smooth shapes) to high frequency (fine "
                "detail). This slider discards everything after the Nth "
                "coefficient. Try 10 to keep only broad shapes, or 64 to "
                "keep everything."
            ),
        )

    # Show the scaled quantisation table
    with st.expander("Advanced: view the quantisation table being used"):
        st.markdown(
            "Each number below is a divisor. DCT coefficients are divided by "
            "these values and rounded — larger divisors mean more rounding "
            "(more loss). The table values increase towards the bottom-right "
            "because those correspond to high-frequency detail that the eye "
            "is less sensitive to."
        )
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

    m1, m2, m3 = st.columns(3)
    m1.metric("PSNR", f"{psnr:.2f} dB" if psnr != float("inf") else "Inf (identical)")
    m2.metric("Quality Verdict", psnr_quality_label(psnr))
    m3.metric(
        "Est. Compression Ratio",
        f"{ratio:.1f}:1",
        help="How many times smaller the data is. 10:1 means ~10x smaller.",
    )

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
        "Pick any 8x8 block from the image to see each step of the "
        "compression pipeline applied to it. This is the best way to "
        "understand what the DCT actually *does* to your pixels."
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
    dct_dequantised = dequantise_block(dct_quantised, q_table)
    recon_block = inverse_dct_block(dct_dequantised)
    recon_block = np.clip(recon_block, 0, 255)

    # Visual pipeline
    fig = create_block_visualisation(block, dct_trunc, dct_quantised, recon_block)
    st.pyplot(fig)
    plt.close(fig)

    # Interpretation
    dc_val = dct_raw[0, 0]
    nonzero_ac = np.count_nonzero(dct_quantised) - (
        1 if dct_quantised[0, 0] != 0 else 0
    )
    st.markdown(
        f"**DC coefficient** (average brightness): **{dc_val:.1f}** — "
        f"this single number captures the block's overall tone.  \n"
        f"**Non-zero AC coefficients** after compression: **{nonzero_ac}** / 63 "
        f"— these are the detail values that survived quantisation. "
        f"{'All detail preserved.' if nonzero_ac == 63 else 'The rest were rounded to zero (lost).' if nonzero_ac > 0 else 'All detail was lost — only the average brightness remains.'}"
    )

    # Raw numbers behind an expander so they don't overwhelm beginners
    with st.expander("View raw coefficient tables"):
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


if __name__ == "__main__":
    main()
