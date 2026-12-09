use image::GrayImage;

/// Raw sharpness signal, measured per cell of a [`GRID`]×[`GRID`] grid and
/// summarized as the mean of the [`TOP_CELLS`] sharpest cells. Each cell
/// scores `0.6·laplacian_var + 0.4·tenengrad` on a noise-corrected basis
/// (see below). The pipeline normalizes across photos *within a group* via
/// z-score → sigmoid in [`finalize_group`]; with the per-cell values at hand
/// it compares frames on the cells the whole group is sharpest in (where the
/// shot is focused) rather than each frame's own best cell, so a frame whose
/// focus slipped to the background no longer reads as sharp.
///
/// **Resolution.** The pipeline feeds a detail image (long edge
/// [`crate::ingest::DETAIL_LONG_EDGE`]) when the source is larger than the
/// thumbnail: missed focus and slight motion blur — what separates burst
/// frames — vanish at thumbnail size. Thumbnail-sized input (under
/// [`DETAIL_MIN_EDGE`]) is first 2×2 box-downsampled, as before.
///
/// **Noise robustness.** Laplacian variance and gradient magnitude respond to
/// sensor noise exactly like they respond to fine detail, so a noisier frame
/// of a burst would read as *sharper*. Countermeasures, both cheap:
/// 1. small inputs are measured on a 2×2 box-downsampled copy — pixel noise
///    variance drops 4× while real edges (which span several pixels) survive;
///    a detail image is already averaged down from the full-size frame;
/// 2. the residual noise floor, estimated from the flattest patches, is
///    subtracted from both terms (for i.i.d. noise of σ the 4-neighbour
///    Laplacian has variance 20σ², and each Sobel axis 12σ²).
///
/// [`finalize_group`]: super::finalize_group
pub fn raw(gray: &GrayImage) -> f32 {
    measure(gray).raw
}

/// Cells per side of the sharpness grid.
pub const GRID: usize = 6;
/// How many of the sharpest cells make up the scalar summary.
pub const TOP_CELLS: usize = 3;
/// Inputs whose long edge is below this are treated as thumbnails (and
/// downsampled before measuring).
pub const DETAIL_MIN_EDGE: u32 = 1600;

/// Sharpness of one image: the scalar summary plus the per-cell values
/// (row-major, `GRID × GRID`; empty when the image is too small).
#[derive(Debug, Clone, PartialEq)]
pub struct Sharpness {
    pub raw: f32,
    pub cells: Vec<f32>,
}

pub fn measure(gray: &GrayImage) -> Sharpness {
    let small = gray.width().max(gray.height()) < DETAIL_MIN_EDGE;
    let owned;
    let img = if small && gray.width() >= 128 && gray.height() >= 128 {
        owned = downsample_2x(gray);
        &owned
    } else {
        gray
    };
    let sigma = if img.width() >= 16 && img.height() >= 16 {
        super::noise::estimate_noise_sigma(img)
    } else {
        0.0
    };
    let cells = grid_cells(img, sigma);
    Sharpness { raw: top_mean(&cells, TOP_CELLS), cells }
}

/// Mean of the `k` largest values (all of them when there are fewer).
pub fn top_mean(values: &[f32], k: usize) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    let k = k.clamp(1, v.len());
    v[..k].iter().sum::<f32>() / k as f32
}

/// 2×2 box downsample (odd trailing row/column dropped).
fn downsample_2x(gray: &GrayImage) -> GrayImage {
    let (w, h) = (gray.width() / 2, gray.height() / 2);
    let src = gray.as_raw();
    let stride = gray.width() as usize;
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h as usize {
        let r0 = 2 * y * stride;
        let r1 = r0 + stride;
        for x in 0..w as usize {
            let c = 2 * x;
            let sum = src[r0 + c] as u16 + src[r0 + c + 1] as u16 + src[r1 + c] as u16
                + src[r1 + c + 1] as u16;
            out.push(((sum + 2) / 4) as u8);
        }
    }
    GrayImage::from_raw(w, h, out).expect("buffer matches dimensions")
}

/// Noise-corrected sharpness of every grid cell. Empty when the cells would
/// be too small for a meaningful gradient window.
fn grid_cells(gray: &GrayImage, noise_sigma: f32) -> Vec<f32> {
    let lap_floor = 20.0 * noise_sigma * noise_sigma;
    let grad_floor = 24.0 * noise_sigma * noise_sigma;
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let (cw, ch) = (w / GRID, h / GRID);
    if cw < 8 || ch < 8 {
        return Vec::new();
    }
    let buf = gray.as_raw();
    let mut out = Vec::with_capacity(GRID * GRID);
    for gy in 0..GRID {
        for gx in 0..GRID {
            let (x, y) = (gx * cw, gy * ch);
            let lv = laplacian_variance_window(buf, w, x, y, cw, ch);
            let tg = tenengrad_window(buf, w, x, y, cw, ch);
            let lv = (lv - lap_floor).max(0.0);
            // tenengrad is a mean magnitude; remove the noise share in the
            // squared domain where independent contributions add.
            let tg = (tg * tg - grad_floor).max(0.0).sqrt();
            out.push(0.6 * lv + 0.4 * tg);
        }
    }
    out
}

/// Window-based Laplacian variance — reads directly from the parent gray
/// buffer instead of allocating a `crop_imm(...).to_image()` per ROI.
/// `(x, y)` is the ROI's top-left in pixels, `w × h` its size.
fn laplacian_variance_window(buf: &[u8], stride: usize, x: usize, y: usize, w: usize, h: usize) -> f32 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let n = (w - 2) * (h - 2);
    // f64 accumulators: a detail-image cell holds ~10⁵ pixels, enough for
    // f32 sums of squares to lose the variance in rounding.
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for ry in 1..h - 1 {
        let row = (y + ry) * stride + x;
        let row_up = (y + ry - 1) * stride + x;
        let row_dn = (y + ry + 1) * stride + x;
        for rx in 1..w - 1 {
            let c = buf[row + rx] as i32;
            let u = buf[row_up + rx] as i32;
            let d = buf[row_dn + rx] as i32;
            let l = buf[row + rx - 1] as i32;
            let r = buf[row + rx + 1] as i32;
            let v = (4 * c - u - d - l - r) as f64;
            sum += v;
            sum_sq += v * v;
        }
    }
    let nf = n as f64;
    let mean = sum / nf;
    ((sum_sq / nf) - mean * mean) as f32
}

fn tenengrad_window(buf: &[u8], stride: usize, x: usize, y: usize, w: usize, h: usize) -> f32 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for ry in 1..h - 1 {
        let row = (y + ry) * stride + x;
        let row_up = (y + ry - 1) * stride + x;
        let row_dn = (y + ry + 1) * stride + x;
        for rx in 1..w - 1 {
            let ul = buf[row_up + rx - 1] as f32;
            let uu = buf[row_up + rx] as f32;
            let ur = buf[row_up + rx + 1] as f32;
            let ml = buf[row + rx - 1] as f32;
            let mr = buf[row + rx + 1] as f32;
            let dl = buf[row_dn + rx - 1] as f32;
            let dd = buf[row_dn + rx] as f32;
            let dr = buf[row_dn + rx + 1] as f32;
            let sx = -ul - 2.0 * ml - dl + ur + 2.0 * mr + dr;
            let sy = -ul - 2.0 * uu - ur + dl + 2.0 * dd + dr;
            sum += (sx * sx + sy * sy).sqrt() as f64;
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { (sum / count as f64) as f32 }
}

/// Noise-corrected Laplacian variance of a region of `gray` (`x, y, w, h` in
/// pixels, clamped to the image): the face detector's per-face sharpness.
/// `noise_sigma` is the image's noise estimate (see [`measure`]).
#[cfg(feature = "onnx")]
pub(crate) fn region_sharpness(gray: &GrayImage, x: u32, y: u32, w: u32, h: u32, noise_sigma: f32) -> f32 {
    let (iw, ih) = (gray.width(), gray.height());
    let x = x.min(iw.saturating_sub(1));
    let y = y.min(ih.saturating_sub(1));
    let w = w.min(iw - x) as usize;
    let h = h.min(ih - y) as usize;
    let lv = laplacian_variance_window(gray.as_raw(), iw as usize, x as usize, y as usize, w, h);
    (lv - 20.0 * noise_sigma * noise_sigma).max(0.0)
}

/// Variance of the 4-neighbor Laplacian over a grayscale region — a standard
/// focus/sharpness measure. Exposed crate-wide so the face detector can reuse it
/// on face crops (see `scoring::face_yunet`); only that ONNX-gated path uses it.
#[cfg(feature = "onnx")]
pub(crate) fn laplacian_variance(roi: &GrayImage) -> f32 {
    let (w, h) = (roi.width() as i32, roi.height() as i32);
    if w < 3 || h < 3 {
        return 0.0;
    }
    let cap = ((w - 2) * (h - 2)) as usize;
    let mut vals: Vec<f32> = Vec::with_capacity(cap);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let c = roi.get_pixel(x as u32, y as u32).0[0] as i32;
            let u = roi.get_pixel(x as u32, (y - 1) as u32).0[0] as i32;
            let d = roi.get_pixel(x as u32, (y + 1) as u32).0[0] as i32;
            let l = roi.get_pixel((x - 1) as u32, y as u32).0[0] as i32;
            let r = roi.get_pixel((x + 1) as u32, y as u32).0[0] as i32;
            vals.push((4 * c - u - d - l - r) as f32);
        }
    }
    let n = vals.len() as f32;
    let mean = vals.iter().sum::<f32>() / n;
    vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    fn checkerboard(size: u32, cell: u32) -> GrayImage {
        let mut img = GrayImage::new(size, size);
        for (x, y, p) in img.enumerate_pixels_mut() {
            let v = if ((x / cell) + (y / cell)) % 2 == 0 { 0 } else { 255 };
            *p = Luma([v]);
        }
        img
    }

    fn solid_gray(size: u32, v: u8) -> GrayImage {
        let mut img = GrayImage::new(size, size);
        for p in img.pixels_mut() {
            *p = Luma([v]);
        }
        img
    }

    #[test]
    fn flat_image_has_zero_sharpness() {
        assert_eq!(raw(&solid_gray(128, 128)), 0.0);
    }

    #[test]
    fn checkerboard_outranks_flat() {
        let sharp = raw(&checkerboard(256, 4));
        let flat = raw(&solid_gray(256, 128));
        assert!(sharp > flat * 100.0, "sharp={} flat={}", sharp, flat);
    }

    #[test]
    fn fine_pattern_outranks_coarse() {
        let fine = raw(&checkerboard(256, 2));
        let coarse = raw(&checkerboard(256, 32));
        assert!(fine > coarse, "fine={} coarse={}", fine, coarse);
    }

    #[test]
    fn measure_reports_a_full_grid() {
        let m = measure(&checkerboard(512, 4));
        assert_eq!(m.cells.len(), GRID * GRID);
        assert!((m.raw - top_mean(&m.cells, TOP_CELLS)).abs() < 1e-3);
    }

    #[test]
    fn cells_locate_the_sharp_region() {
        // Detail-sized image: sharp texture in the top-left cell only.
        let mut img = solid_gray(1800, 128);
        for (x, y, p) in img.enumerate_pixels_mut() {
            if x < 300 && y < 300 {
                *p = Luma([if ((x / 3) + (y / 3)) % 2 == 0 { 40 } else { 220 }]);
            }
        }
        let m = measure(&img);
        let best = m.cells.iter().cloned().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
        assert_eq!(best, 0);
        assert!(m.cells[GRID * GRID - 1] < 1.0);
    }

    #[test]
    fn tiny_images_degrade_instead_of_panicking() {
        // Regression: short edge < 64 used to make the ROI larger than the
        // image and index out of bounds inside the window loops.
        for (w, h) in [(1u32, 1u32), (7, 7), (10, 40), (63, 100)] {
            let img = GrayImage::from_pixel(w, h, image::Luma([128]));
            let v = raw(&img); // must not panic
            assert!(v >= 0.0);
        }
    }
}
