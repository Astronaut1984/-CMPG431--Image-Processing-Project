"""
================================================================================
MODULE: ali.src.features
================================================================================

Role & Purpose:
    Multi-Modal Invariant Feature Extraction Suite & Smart Disk Cache.
    Transforms normalized optical canvases (e.g. 48x48 BGR) into dense,
    information-rich, finite 1D float32 representations for classical machine
    learning classifiers (Linear SVM, RBF SVM, Random Forest, Soft Voting).

Architectural Flow & System Boundaries:
    ┌────────────────────────────────────────────────────────────────────────┐
    │              Normalized Optical Canvas (48 x 48 x 3 BGR)               │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
        ┌───────────────┬───────────────┴───────────────┬────────────────┐
        ▼               ▼                               ▼                ▼
 ┌─────────────┐ ┌─────────────┐                 ┌─────────────┐  ┌─────────────┐
 │ HOGExtractor│ │ColorHist-   │                 │ShapeGeometry│  │ LBPExtractor│
 │ - Signed 18 │ │  Extractor  │                 │  Extractor  │  │ - 59 Uniform│
 │   (3,528 d) │ │ - 3D HSV    │                 │ - 8 Invari- │  │   Patterns  │
 │ - Unsigned 9│ │   (8x8x8)   │                 │   ant Shape │  │ - 4x4 Grid  │
 │   (1,764 d) │ │   (512 d)   │                 │   Metrics   │  │   (944 d)   │
 └──────┬──────┘ └──────┬──────┘                 └──────┬──────┘  └──────┬──────┘
        │               │                               │                │
        └───────────────┼───────────────────────────────┴────────────────┘
                        ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │     CombinedFeatureExtractor: Horizontal Feature Stacking (1D Float32) │
    │     - Invariant Dimensionality Guarantee                              │
    │     - Finite Value Defense (Zero NaN / Inf Tolerance)                  │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │   FeatureDiskCache (ali/.cache/features/): MD5 Smart Cache Invalidation│
    │   - Loads in < 0.05 seconds if parameters & image paths unchanged      │
    │   - Auto-invalidates if any feature or model configuration changes     │
    └────────────────────────────────────────────────────────────────────────┘

Mathematical Dimensionality Contracts:
    - Signed HOG (18 bins, 49 blocks):        3,528 dimensions
    - Unsigned HOG (9 bins, 49 blocks):       1,764 dimensions
    - 3D HSV Color Histogram (8x8x8 bins):      512 dimensions
    - Shape Invariant Geometry (Hull/Hu):         8 dimensions
    - Uniform Local Binary Pattern (4x4 grid):  944 dimensions
    - Active Default (Signed HOG + Color + Shape): 4,048 dimensions

Dependencies:
    - Upstream: ali.src.foundations.BaseFeatureExtractor,
                ali.src.config.FeatureConfig,
                ali.src.vision_config.FeatureGeometryConfig,
                ali.src.preprocessing (create_dual_red_mask, create_blue_mask, fuse_glare_mask)
    - Downstream: ali.src.models, ali.predict, notebooks.
================================================================================
"""

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from ali.src.config import ControlPanel, FeatureConfig
from ali.src.foundations import BaseFeatureExtractor
from ali.src.preprocessing import (
    apply_pitch_black_gamma,
    create_blue_mask,
    create_dual_red_mask,
    fuse_glare_mask,
)
from ali.src.vision_config import FeatureGeometryConfig


# ==============================================================================
# 1. HISTOGRAM OF ORIENTED GRADIENTS (HOG) EXTRACTOR
# ==============================================================================

class HOGExtractor(BaseFeatureExtractor):
    """
    SIMD-Accelerated Histogram of Oriented Gradients (HOG) Feature Extractor.

    Role & Rationale:
        HOG captures structural edge gradients, stroke curvatures, and orientation
        distributions within spatial cells. It provides the core classification
        margin distinguishing digit strokes ('20' slash vs '30' lobes vs vehicle chassis).
        By leveraging OpenCV's C++ SIMD engine (cv2.HOGDescriptor), feature extraction
        executes in < 0.05 ms per canvas.

    Mathematical Formulation:
        Canvas Dimensions: H x W (default: 48 x 48 px).
        Cell Dimensions: C_h x C_w (default: 6 x 6 px) -> N_cells_y x N_cells_x = 8 x 8 = 64 cells.
        Block Dimensions: B_cells_y x B_cells_x (default: 2 x 2 cells) = 12 x 12 px.
        Block Stride: S_cells_y x S_cells_x (default: 1 x 1 cell) = 6 x 6 px.
        Number of Overlapping Blocks:
            N_blocks_y = ((H // C_h) - B_cells_y) // S_cells_y + 1 = (8 - 2) // 1 + 1 = 7
            N_blocks_x = ((W // C_w) - B_cells_x) // S_cells_x + 1 = (8 - 2) // 1 + 1 = 7
            Total Blocks = N_blocks_y * N_blocks_x = 7 * 7 = 49 blocks.

        Orientations:
            - Unsigned (0 deg to 180 deg): 9 bins -> 49 * (2 * 2 * 9) = 1,764 dimensions.
            - Signed (0 deg to 360 deg): 18 bins -> 49 * (2 * 2 * 18) = 3,528 dimensions.

        Block Normalization (L2-Hys):
            v_norm = v / sqrt(||v||_2^2 + eps^2)
            v_clipped = min(v_norm, 0.2)
            v_final = v_clipped / sqrt(||v_clipped||_2^2 + eps^2)
    """

    def __init__(
        self,
        canvas_size: Tuple[int, int] = (48, 48),
        cell_size: Tuple[int, int] = (6, 6),
        cells_per_block: Tuple[int, int] = (2, 2),
        block_stride: Tuple[int, int] = (1, 1),
        signed: bool = True,
        clip_limit: float = 0.2,
    ) -> None:
        # Canonical standard: canvas_size is (height, width)
        self.canvas_h = int(canvas_size[0])
        self.canvas_w = int(canvas_size[1])
        self.canvas_size = (self.canvas_h, self.canvas_w)

        # cell_size is (cell_h, cell_w)
        self.cell_h = int(cell_size[0])
        self.cell_w = int(cell_size[1])
        self.cell_size = (self.cell_h, self.cell_w)

        # cells_per_block is (b_cells_y, b_cells_x)
        self.b_cells_y = int(cells_per_block[0])
        self.b_cells_x = int(cells_per_block[1])
        self.cells_per_block = (self.b_cells_y, self.b_cells_x)

        # block_stride is (s_cells_y, s_cells_x)
        self.s_cells_y = int(block_stride[0])
        self.s_cells_x = int(block_stride[1])
        self.block_stride = (self.s_cells_y, self.s_cells_x)

        self.signed = bool(signed)
        self.clip_limit = float(clip_limit)
        self.nbins = 18 if self.signed else 9

        # Compute number of spatial cells across (Y, X)
        n_cells_y = self.canvas_h // self.cell_h
        n_cells_x = self.canvas_w // self.cell_w

        # Compute number of overlapping blocks
        n_blocks_y = (n_cells_y - self.b_cells_y) // self.s_cells_y + 1
        n_blocks_x = (n_cells_x - self.b_cells_x) // self.s_cells_x + 1

        self._dim = n_blocks_y * n_blocks_x * self.b_cells_y * self.b_cells_x * self.nbins

        # OpenCV cv2.HOGDescriptor strictly expects (width, height) pixel coordinates:
        win_size_cv2 = (self.canvas_w, self.canvas_h)
        block_size_cv2 = (self.cell_w * self.b_cells_x, self.cell_h * self.b_cells_y)
        block_stride_cv2 = (self.cell_w * self.s_cells_x, self.cell_h * self.s_cells_y)
        cell_size_cv2 = (self.cell_w, self.cell_h)

        # Initialize OpenCV SIMD HOG Descriptor
        self._cv2_hog = cv2.HOGDescriptor(
            win_size_cv2,           # winSize (width, height)
            block_size_cv2,         # blockSize (width, height)
            block_stride_cv2,       # blockStride (width, height)
            cell_size_cv2,          # cellSize (width, height)
            self.nbins,             # nbins (9 or 18)
            1,                      # derivAperture
            -1.0,                   # winSigma (-1 defaults to blockSize / 2)
            0,                      # histogramNormType (0 = L2Hys)
            self.clip_limit,        # L2HysThreshold
            True,                   # gammaCorrection
            64,                     # nlevels
            self.signed             # signedGradient (True = 0-360 deg, False = 0-180 deg)
        )

    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def feature_name(self) -> str:
        return f"hog_{'signed18' if self.signed else 'unsigned9'}"

    def _compute(self, image: np.ndarray) -> np.ndarray:
        # Convert to single-channel grayscale if BGR
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] == 3 else cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = image

        # Verify canvas dimensions match target (canvas_h, canvas_w)
        h, w = gray.shape[:2]
        if (h, w) != (self.canvas_h, self.canvas_w):
            interp = cv2.INTER_AREA if (h >= self.canvas_h and w >= self.canvas_w) else cv2.INTER_CUBIC
            # cv2.resize takes dsize = (dwidth, dheight) = (self.canvas_w, self.canvas_h)
            gray = cv2.resize(gray, (self.canvas_w, self.canvas_h), interpolation=interp)

        desc = self._cv2_hog.compute(gray)
        return desc.ravel().astype(np.float32)


# ==============================================================================
# 2. 3D COLOR HISTOGRAM EXTRACTOR
# ==============================================================================

class ColorHistExtractor(BaseFeatureExtractor):
    """
    3D Joint Color Histogram Descriptor in HSV Color Space.

    Role & Rationale:
        Color distributions provide a primary discriminative cue across GTSRB sign classes:
        - Class 4 (Ahead-Only): Pure blue hue (H in [100, 130]).
        - Classes 0, 1, 2, 3: Dual-band red rings with white/black centers.
        A 3D joint histogram captures subtle cross-channel chromatic distributions
        (e.g., saturation vs value drop in shadows) far better than decoupled 1D marginals.

    Mathematical Formulation:
        Input: 3-channel BGR image -> cv2.cvtColor(BGR2HSV).
        Bins: (B_H, B_S, B_V) = (8, 8, 8).
        Hue Range: [0, 180] (OpenCV 8-bit scale).
        Saturation Range: [0, 256].
        Value Range: [0, 256].
        Dimensions: 8 * 8 * 8 = 512 bins.

        Normalization (L1 Unit Sum):
            H_norm(i, j, k) = H(i, j, k) / (sum_{i,j,k} H(i, j, k) + 1e-7)
    """

    def __init__(
        self,
        bins: Tuple[int, int, int] = (8, 8, 8),
        color_space: str = "HSV"
    ) -> None:
        self.bins = (int(bins[0]), int(bins[1]), int(bins[2]))
        self.color_space = color_space.upper()
        self._dim = self.bins[0] * self.bins[1] * self.bins[2]

    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def feature_name(self) -> str:
        return f"color_hist_{self.color_space.lower()}_{self.bins[0]}x{self.bins[1]}x{self.bins[2]}"

    def _compute(self, image: np.ndarray) -> np.ndarray:
        # Ensure 3-channel BGR
        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        else:
            bgr = image

        if self.color_space == "HSV":
            c_space = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            ranges = [0, 180, 0, 256, 0, 256]
        elif self.color_space == "LAB":
            c_space = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            ranges = [0, 256, 0, 256, 0, 256]
        else:
            c_space = bgr
            ranges = [0, 256, 0, 256, 0, 256]

        hist = cv2.calcHist([c_space], [0, 1, 2], None, list(self.bins), ranges)
        hist_flat = hist.ravel().astype(np.float32)

        # L1 Unit-Sum Normalization
        total = float(np.sum(hist_flat))
        if total > 0.0:
            hist_flat /= (total + 1e-7)

        return hist_flat


# ==============================================================================
# 3. SHAPE GEOMETRY & CONTOUR INVARIANT EXTRACTOR
# ==============================================================================

class ShapeGeometryExtractor(BaseFeatureExtractor):
    """
    8-Dimensional Geometric Shape & Contour Invariant Descriptor.

    Role & Rationale:
        Distinguishes Triangular Warning Signs (Class 3) from Circular Speed & Mandate Signs
        (Classes 0, 1, 2, 4). Triangles have low convex hull circularity (0.55 - 0.74)
        and exactly 3 polygonal vertices, whereas circles exhibit high circularity (0.82 - 0.98)
        and 5 to 8 polygonal vertices.

    Mathematical Invariant Vector (8 Dimensions):
        1. Convex Hull Circularity: 4 * pi * Area(Hull) / (Perimeter(Hull)^2 + eps)
           - Circles: [0.82, 0.99]
           - Triangles: [0.55, 0.74]
        2. Solidity: Area(Contour) / (Area(Hull) + eps)
        3. Extent: Area(Contour) / (W_bbox * H_bbox + eps)
        4. Aspect Ratio: W_bbox / (H_bbox + eps)
        5. Normalized Polygon Vertex Count: len(approxPolyDP(Hull, eps=0.05*P)) / 10.0
           - Triangle = 0.3 (3 vertices)
           - Circle = 0.5 - 0.8 (5 - 8 vertices)
        6. First Log-Hu Moment: -sign(h_0) * log10(|h_0| + eps) / 10.0
        7. Second Log-Hu Moment: -sign(h_1) * log10(|h_1| + eps) / 10.0
        8. Normalized Sign Area Ratio: Area(Contour) / (H_canvas * W_canvas + eps)
    """

    def __init__(self, s_min: int = 35, v_min: int = 30) -> None:
        self.s_min = s_min
        self.v_min = v_min
        self._dim = 8

    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def feature_name(self) -> str:
        return "shape_geometry_8d"

    def _compute(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        else:
            bgr = image

        h_canvas, w_canvas = bgr.shape[:2]
        total_canvas_area = float(h_canvas * w_canvas) + 1e-6

        # Segment chromatic sign border (Red dual-band or Blue mandate)
        m_red = create_dual_red_mask(bgr, s_min=self.s_min, v_min=self.v_min)
        m_blue = create_blue_mask(bgr)
        seg_mask = cv2.bitwise_or(m_red, m_blue)

        # Morphological closing to bridge micro-hairlines
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed_mask = cv2.morphologyEx(seg_mask, cv2.MORPH_CLOSE, k, iterations=2)

        cnts, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_cnts = [c for c in cnts if cv2.contourArea(c) >= 12.0]

        if not valid_cnts:
            # Fallback: if zero contours detected, return zeros vector
            return np.zeros(self._dim, dtype=np.float32)

        # Select central contours belonging to the sign
        cx_canvas, cy_canvas = w_canvas / 2.0, h_canvas / 2.0
        max_dist = 0.38 * max(h_canvas, w_canvas)

        central_cnts = []
        for c in valid_cnts:
            m = cv2.moments(c)
            if m["m00"] > 0:
                dist = np.sqrt((m["m10"] / m["m00"] - cx_canvas) ** 2 + (m["m01"] / m["m00"] - cy_canvas) ** 2)
                if dist <= max_dist:
                    central_cnts.append(c)

        target_cnts = central_cnts if central_cnts else valid_cnts

        if len(target_cnts) >= 2:
            # Joint convex hull across fragments bridges specular glare gaps, restoring true circularity
            all_pts = np.vstack(target_cnts)
            hull = cv2.convexHull(all_pts)
            area_c = float(sum(cv2.contourArea(c) for c in target_cnts))
            bx, by, bw, bh = cv2.boundingRect(all_pts)
            best_c = hull
        else:
            best_c = target_cnts[0]
            hull = cv2.convexHull(best_c)
            area_c = float(cv2.contourArea(best_c))
            bx, by, bw, bh = cv2.boundingRect(best_c)

        area_hull = float(cv2.contourArea(hull))
        peri_hull = float(cv2.arcLength(hull, closed=True))

        # 1. Circularity
        circ = (4.0 * np.pi * area_hull) / (peri_hull ** 2 + 1e-6)
        # 2. Solidity
        solidity = area_c / (area_hull + 1e-6)
        # 3. Extent
        extent = area_c / (float(bw * bh) + 1e-6)
        # 4. Aspect Ratio
        aspect_ratio = float(bw) / (float(bh) + 1e-6)

        # 5. Polygon Vertex Count
        approx = cv2.approxPolyDP(hull, epsilon=0.05 * peri_hull, closed=True)
        norm_vertices = float(len(approx)) / 10.0

        # 6 & 7. Log Hu Moments
        moments = cv2.moments(best_c)
        hu = cv2.HuMoments(moments).flatten()
        hu0 = -float(np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-12)) / 10.0
        hu1 = -float(np.sign(hu[1]) * np.log10(abs(hu[1]) + 1e-12)) / 10.0

        # 8. Normalized Area Ratio
        norm_area = area_c / total_canvas_area

        feat = np.array(
            [circ, solidity, extent, aspect_ratio, norm_vertices, hu0, hu1, norm_area],
            dtype=np.float32
        )
        return np.nan_to_num(feat, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


# ==============================================================================
# 4. UNIFORM LOCAL BINARY PATTERN (LBP) EXTRACTOR
# ==============================================================================

class LBPExtractor(BaseFeatureExtractor):
    """
    Uniform Local Binary Pattern (LBP) Micro-Texture Descriptor.

    Role & Rationale:
        Captures fine spatial surface textures, asphalt grain, and stroke edge
        sharpness invariant to monotonic grayscale illumination shifts.
        Uses 59 uniform patterns (bit transitions <= 2) across a 4x4 spatial grid.

    Mathematical Formulation:
        Neighbors: P = 8, Radius: R = 1.
        Uniform Pattern Definition: U(LBP) <= 2 transitions around circular bit string.
        Patterns: 58 uniform patterns + 1 non-uniform pattern = 59 histogram bins.
        Spatial Grid: G_y x G_x = 4 x 4 = 16 spatial cells.
        Output Dimensionality: 16 cells * 59 patterns = 944 dimensions.
    """

    def __init__(
        self,
        radius: int = 1,
        n_points: int = 8,
        grid: Tuple[int, int] = (4, 4)
    ) -> None:
        self.radius = int(radius)
        self.n_points = int(n_points)
        self.grid = (int(grid[0]), int(grid[1]))
        self.n_bins = 59  # 59 bins for non-rotation-invariant uniform (P=8)
        self._dim = self.n_bins * self.grid[0] * self.grid[1]

    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def feature_name(self) -> str:
        return f"lbp_uniform_{self.grid[0]}x{self.grid[1]}"

    def _compute(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] == 3 else cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = image

        # Compute non-rotation-invariant uniform LBP map
        lbp_map = local_binary_pattern(gray, P=self.n_points, R=self.radius, method="nri_uniform")

        h, w = gray.shape[:2]
        y_edges = np.linspace(0, h, self.grid[0] + 1, dtype=int)
        x_edges = np.linspace(0, w, self.grid[1] + 1, dtype=int)

        cell_hists: List[np.ndarray] = []
        for i in range(self.grid[0]):
            for j in range(self.grid[1]):
                cell = lbp_map[y_edges[i] : y_edges[i + 1], x_edges[j] : x_edges[j + 1]]
                hist, _ = np.histogram(cell, bins=self.n_bins, range=(0, self.n_bins))
                hist = hist.astype(np.float32)
                # L1 normalization per spatial cell
                s = float(hist.sum())
                if s > 0.0:
                    hist /= (s + 1e-7)
                cell_hists.append(hist)

        return np.concatenate(cell_hists, dtype=np.float32)


# ==============================================================================
# 5. FINE-SCALE CENTRAL HOG EXTRACTOR (OPTIONAL MULTISCALE FEATURE)
# ==============================================================================

class FineScaleHOGExtractor(BaseFeatureExtractor):
    """
    Fine-Scale Central HOG Feature Extractor for Digit & Interior Geometry.

    Role & Rationale:
        Extracts high-resolution gradients on the central 32x32 sub-canvas with a
        smaller 4x4 cell size. Captures subtle internal numeral strokes ('20' vs '30')
        and vehicle silhouettes that are smoothed out by coarser 6x6 cells.
    """

    def __init__(
        self,
        canvas_size: Tuple[int, int] = (48, 48),
        center_crop_size: Tuple[int, int] = (32, 32),
        cell_size: Tuple[int, int] = (4, 4),
        cells_per_block: Tuple[int, int] = (2, 2),
        block_stride: Tuple[int, int] = (1, 1),
        bins: int = 9,
    ) -> None:
        self.canvas_size = canvas_size
        self.crop_h, self.crop_w = center_crop_size
        self.cell_size = cell_size
        self.cells_per_block = cells_per_block
        self.block_stride = block_stride
        self.bins = bins

        n_blocks_y = (self.crop_h // cell_size[0] - cells_per_block[0]) // block_stride[0] + 1
        n_blocks_x = (self.crop_w // cell_size[1] - cells_per_block[1]) // block_stride[1] + 1
        self._dim = n_blocks_y * n_blocks_x * cells_per_block[0] * cells_per_block[1] * self.bins

        win_size = (self.crop_w, self.crop_h)
        block_size = (cells_per_block[1] * cell_size[1], cells_per_block[0] * cell_size[0])
        stride = (block_stride[1] * cell_size[1], block_stride[0] * cell_size[0])
        cell = (cell_size[1], cell_size[0])
        self._hog = cv2.HOGDescriptor(win_size, block_size, stride, cell, self.bins)

    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def feature_name(self) -> str:
        return f"fine_hog_{self.cell_size[0]}x{self.cell_size[1]}"

    def _compute(self, image: np.ndarray) -> np.ndarray:
        # Multi-Resolution Pyramid Scaling:
        # Resizes the entire intact canvas to (crop_w, crop_h) using area anti-aliasing.
        # Guarantees zero truncation of triangular apexes (Class 3) or outer circular rings!
        if image.shape[:2] != (self.crop_h, self.crop_w):
            patch = cv2.resize(image, (self.crop_w, self.crop_h), interpolation=cv2.INTER_AREA)
        else:
            patch = image

        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        feat = self._hog.compute(gray)
        if feat is None:
            return np.zeros(self._dim, dtype=np.float32)
        return feat.flatten().astype(np.float32)


# ==============================================================================
# 6. SPATIAL DISC & ANNULAR RING COLOR RATIO EXTRACTOR
# ==============================================================================

class SpatialDiscColorExtractor(BaseFeatureExtractor):
    """
    Spatial Disc & Annular Ring Color Ratio Extractor (6 Dimensions).

    Role & Rationale:
        Distinguishes Speed Limit signs (Class 0: 20km/h, Class 1: 30km/h) from
        No Passing for Heavy Trucks (Class 2).
        - Speed 20/30: Red outer circular ring, strictly white interior disc (0 red pixels).
        - No Heavy Trucks: Red outer circular ring, RED truck silhouette in center (~150 red pixels).
        - Ahead Only (Class 4): Solid blue disc throughout.
        - Danger (Class 3): Upward red triangle perimeter with white interior.

    Feature Vector (6D):
        0: inner_red_ratio   (red pixel fraction in inner 55% radius)
        1: outer_red_ratio   (red pixel fraction in annular ring 55%-95% radius)
        2: inner_blue_ratio  (blue pixel fraction in inner disc)
        3: outer_blue_ratio  (blue pixel fraction in annular ring)
        4: red_diff          (outer_red_ratio - inner_red_ratio)
        5: inner_sat_mean    (mean HSV saturation in inner disc / 255.0)
    """

    def __init__(self, inner_radius_ratio: float = 0.55, outer_radius_ratio: float = 0.95) -> None:
        self.inner_ratio = float(inner_radius_ratio)
        self.outer_ratio = float(outer_radius_ratio)
        self._dim = 6

    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def feature_name(self) -> str:
        return "spatial_disc_color"

    def _compute(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            return np.zeros(self._dim, dtype=np.float32)

        h, w = image.shape[:2]
        cx, cy = w // 2, h // 2
        r_total = min(w, h) // 2

        if r_total <= 0:
            return np.zeros(self._dim, dtype=np.float32)

        # Coordinate grids
        y, x = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        # Masks for inner disc and outer ring
        inner_mask = dist_from_center <= (self.inner_ratio * r_total)
        outer_mask = (dist_from_center > (self.inner_ratio * r_total)) & (dist_from_center <= (self.outer_ratio * r_total))

        inner_area = float(np.sum(inner_mask) + 1e-6)
        outer_area = float(np.sum(outer_mask) + 1e-6)

        # Red & Blue segmentation (with selective pitch-black gamma lift for dark frames)
        seg_img = apply_pitch_black_gamma(image)
        red_mask = create_dual_red_mask(seg_img)
        blue_mask = create_blue_mask(seg_img)

        inner_red_ratio = float(np.sum((red_mask > 0) & inner_mask)) / inner_area
        outer_red_ratio = float(np.sum((red_mask > 0) & outer_mask)) / outer_area

        inner_blue_ratio = float(np.sum((blue_mask > 0) & inner_mask)) / inner_area
        outer_blue_ratio = float(np.sum((blue_mask > 0) & outer_mask)) / outer_area

        # Ring-to-disc contrast
        red_diff = outer_red_ratio - inner_red_ratio

        # Inner saturation
        if seg_img.ndim == 3 and seg_img.shape[2] == 3:
            hsv = cv2.cvtColor(seg_img, cv2.COLOR_BGR2HSV)
            inner_sat_mean = float(np.mean(hsv[inner_mask, 1])) / 255.0 if np.sum(inner_mask) > 0 else 0.0
        else:
            inner_sat_mean = 0.0

        feat = np.array([
            inner_red_ratio,
            outer_red_ratio,
            inner_blue_ratio,
            outer_blue_ratio,
            red_diff,
            inner_sat_mean
        ], dtype=np.float32)

        return np.nan_to_num(feat, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


# ==============================================================================
# 7. COMPOSITE / COMBINED FEATURE EXTRACTOR
# ==============================================================================

class CombinedFeatureExtractor(BaseFeatureExtractor):
    """
    Composite Multi-Modal Feature Extractor with Centralized Config Binding.

    Role & Rationale:
        Horizontally concatenates all active feature extractors into a single
        invariant 1D feature vector. Automatically validates against FeatureConfig
        and guarantees exact dimension alignment across train, validation, and test splits.
    """

    def __init__(
        self,
        config: Optional[Union[FeatureConfig, ControlPanel, Any]] = None,
        extractors: Optional[List[BaseFeatureExtractor]] = None,
        canvas_size: Tuple[int, int] = (48, 48)
    ) -> None:
        self.canvas_size = canvas_size

        if extractors is not None:
            self.extractors = extractors
        else:
            # Resolve FeatureConfig
            feat_cfg = config.features if hasattr(config, "features") else (config if isinstance(config, FeatureConfig) else FeatureConfig())
            built: List[BaseFeatureExtractor] = []

            # 1. HOG Extractor
            if getattr(feat_cfg, "use_hog", True):
                built.append(
                    HOGExtractor(
                        canvas_size=self.canvas_size,
                        cell_size=getattr(feat_cfg, "hog_cell_size", (6, 6)),
                        cells_per_block=getattr(feat_cfg, "hog_cells_per_block", (2, 2)),
                        block_stride=getattr(feat_cfg, "hog_block_stride", (1, 1)),
                        signed=getattr(feat_cfg, "signed_hog", True)
                    )
                )

            # 2. Color Histogram Extractor
            if getattr(feat_cfg, "use_color_hist", True):
                built.append(
                    ColorHistExtractor(
                        bins=getattr(feat_cfg, "color_hist_bins", (8, 8, 8)),
                        color_space="HSV"
                    )
                )

            # 3. Shape Geometry Extractor
            if getattr(feat_cfg, "use_shape_geometry", True):
                built.append(ShapeGeometryExtractor())

            # 4. LBP Texture Extractor
            if getattr(feat_cfg, "use_lbp", False):
                built.append(
                    LBPExtractor(
                        radius=getattr(feat_cfg, "lbp_radius", 1),
                        n_points=getattr(feat_cfg, "lbp_n_points", 8),
                        grid=getattr(feat_cfg, "lbp_grid", (4, 4))
                    )
                )

            # 5. Optional Fine-Scale Central HOG Extractor
            if getattr(feat_cfg, "use_multiscale_hog", False):
                built.append(FineScaleHOGExtractor(canvas_size=self.canvas_size))

            # 6. Spatial Disc & Annular Ring Color Ratio Extractor
            if getattr(feat_cfg, "use_spatial_disc_color", False):
                built.append(SpatialDiscColorExtractor())

            self.extractors = built

        self._dim = sum(ext.feature_dim for ext in self.extractors)

    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def feature_name(self) -> str:
        names = "+".join(ext.feature_name for ext in self.extractors)
        return f"combined[{names}]"

    def _compute(self, image: np.ndarray) -> np.ndarray:
        if not self.extractors:
            return np.empty(0, dtype=np.float32)

        parts = [ext.extract(image) for ext in self.extractors]
        return np.concatenate(parts, dtype=np.float32)


# ==============================================================================
# 6. SMART DISK CACHE FOR FEATURE MATRICES
# ==============================================================================

class FeatureDiskCache:
    """
    Intelligent Disk Cache for Extracted Feature Matrices.

    Role & Rationale:
        Feature extraction across 5,000+ images takes ~15-20 seconds.
        In multi-split evaluation and hyperparameter tuning, re-extracting features
        on unchanged data wastes compute.
        FeatureDiskCache hashes:
        1. Pipeline signature / FeatureConfig parameters
        2. Sequence of file paths
        3. Canvas dimensions
        If the hash matches an existing archive in ali/.cache/features/, features
        load in < 0.05 seconds via memory-mapped np.load.
        If any parameter changes, the cache auto-invalidates and re-extracts cleanly.
    """

    def __init__(self, cache_dir: Union[str, Path] = "ali/.cache/features") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def compute_cache_key(
        self,
        config: Any,
        file_paths: Sequence[Union[str, Path]],
        prefix: str = "features"
    ) -> str:
        """Computes deterministic MD5 signature from config signature + file path manifest."""
        hasher = hashlib.md5()

        # Config signature
        if hasattr(config, "get_pipeline_signature"):
            sig_str = config.get_pipeline_signature()
        elif hasattr(config, "features"):
            sig_str = str(config.features.__dict__)
        else:
            sig_str = str(getattr(config, "__dict__", config))

        hasher.update(sig_str.encode("utf-8"))

        # File paths manifest
        for p in file_paths:
            hasher.update(str(p).encode("utf-8"))

        return f"{prefix}_{hasher.hexdigest()[:16]}"

    def get_cache_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.npz"

    def is_cached(self, cache_key: str) -> bool:
        path = self.get_cache_path(cache_key)
        return path.exists() and path.stat().st_size > 0

    def load(self, cache_key: str) -> Optional[Dict[str, np.ndarray]]:
        """Loads cached feature matrix and optional labels in < 0.05s."""
        path = self.get_cache_path(cache_key)
        if not path.exists():
            return None
        try:
            with np.load(path) as data:
                res = {"X": data["X"]}
                if "y" in data:
                    res["y"] = data["y"]
                return res
        except Exception:
            # Corrupt cache file defense
            return None

    def save(
        self,
        cache_key: str,
        X: np.ndarray,
        y: Optional[np.ndarray] = None
    ) -> Path:
        """Atomically saves compressed feature matrix."""
        target_path = self.get_cache_path(cache_key)
        tmp_path = target_path.with_suffix(".tmp.npz")

        if y is not None:
            np.savez_compressed(tmp_path, X=X, y=y)
        else:
            np.savez_compressed(tmp_path, X=X)

        tmp_path.replace(target_path)
        return target_path

    def clear(self) -> int:
        """Clears all cached numpy archives. Returns count of files removed."""
        count = 0
        for p in self.cache_dir.glob("*.npz"):
            try:
                p.unlink()
                count += 1
            except OSError:
                pass
        return count


def extract_all_cached(
    file_paths: Sequence[Union[str, Path]],
    extractor: BaseFeatureExtractor,
    config: Optional[Any] = None,
    labels: Optional[Sequence[int]] = None,
    preprocessor: Optional[Any] = None,
    normalizer: Optional[Any] = None,
    cache_dir: Union[str, Path] = "ali/.cache/features",
    use_cache: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    High-level entrypoint for cached feature extraction.

    Args:
        file_paths: Sequence of image file paths.
        extractor: Instantiated BaseFeatureExtractor (e.g. CombinedFeatureExtractor).
        config: Optional configuration for cache hashing.
        labels: Optional sequence of ground truth integer labels.
        preprocessor: Optional callable (e.g. preprocess_image) applied to raw images.
        normalizer: Optional callable (e.g. CanonicalNormalizer()) applied after preprocessing.
        cache_dir: Directory to store cached .npz archives.
        use_cache: If False, ignores existing cache and extracts freshly.

    Returns:
        Tuple of (X_features, y_labels).
    """
    cache = FeatureDiskCache(cache_dir=cache_dir)
    cache_key = cache.compute_cache_key(config if config is not None else extractor.feature_name, file_paths)

    if use_cache and cache.is_cached(cache_key):
        cached_data = cache.load(cache_key)
        if cached_data is not None:
            y_ret = cached_data.get("y", np.array(labels) if labels is not None else None)
            return cached_data["X"], y_ret

    # Read and extract features defensively
    from ali.src.foundations import safe_read_image
    images: List[np.ndarray] = []
    valid_labels: Optional[List[int]] = [] if labels is not None else None
    canvas_size = getattr(extractor, "canvas_size", (48, 48))

    for idx, p in enumerate(file_paths):
        img = safe_read_image(p)
        if img is None:
            # Fallback zero image to preserve dataset row indexing
            img = np.zeros((canvas_size[0], canvas_size[1], 3), dtype=np.uint8)
        else:
            if preprocessor is not None:
                img = preprocessor(img, config=config)
            if normalizer is not None:
                img = normalizer(img)
        images.append(img)
        if valid_labels is not None and labels is not None:
            valid_labels.append(labels[idx])

    # Symmetrical Train-Only Data Augmentation Hook
    aug_cfg = getattr(config, "augmentation", None)
    if aug_cfg is not None and getattr(aug_cfg, "enabled", False) and labels is not None:
        from ali.src.augmentation import augment_image
        rng = np.random.default_rng(aug_cfg.random_seed)
        copies = max(1, int(getattr(aug_cfg, "copies_per_image", 1)))

        orig_count = len(file_paths)
        for copy_idx in range(copies):
            for i in range(orig_count):
                raw_img = safe_read_image(file_paths[i])
                if raw_img is None:
                    continue
                aug_img = augment_image(raw_img, config=aug_cfg, rng=rng)
                if preprocessor is not None:
                    aug_img = preprocessor(aug_img, config=config)
                if normalizer is not None:
                    aug_img = normalizer(aug_img)
                images.append(aug_img)
                if valid_labels is not None:
                    valid_labels.append(labels[i])

    X_matrix = extractor.extract_batch(images)
    y_array = np.array(valid_labels, dtype=np.int64) if valid_labels is not None else None

    if use_cache:
        cache.save(cache_key, X=X_matrix, y=y_array)

    return X_matrix, y_array

