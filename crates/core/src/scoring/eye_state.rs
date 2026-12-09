//! Geometry for the learned eye-open classifier (OCEC).
//!
//! The model itself runs in `face_yunet` (behind the `onnx` feature); this
//! module holds the pure parts — where to crop each eye from YuNet's
//! keypoints, how to resample it to the classifier's input, and how to fold
//! two per-eye probabilities into one per-face value — so they can be unit
//! tested without linking onnxruntime.
//!
//! OCEC (<https://github.com/PINTO0309/OCEC>, MIT) was trained on tight eye
//! crops (median ~22×11 px open, ~14×7 px closed) resized to 24×40, RGB, /255.

use image::RgbImage;

/// Classifier input height × width.
pub const EYE_INPUT_H: usize = 24;
pub const EYE_INPUT_W: usize = 40;

/// Crop width as a multiple of the interocular distance. A human eye opening
/// is roughly half the pupil-to-pupil distance; 0.55 frames the eye plus a
/// thin margin, matching OCEC's tight training crops. Real open eyes scored
/// ≈1.0 for anything from 0.45 to 0.8, so this isn't a sensitive knob.
pub const EYE_CROP_WIDTH_RATIO: f32 = 0.55;

/// Below this interocular distance (thumbnail pixels) an eye is only a few
/// pixels tall — too little signal to call open vs closed. Those faces keep
/// the fallback heuristic.
pub const MIN_INTEROCULAR_PX: f32 = 16.0;

/// When the nose keypoint sits more than this fraction of the interocular
/// distance off the eyes' midpoint (along the eye line), the head is turned
/// far enough that the far eye is foreshortened or hidden behind the nose.
const PROFILE_OFFSET_RATIO: f32 = 0.35;

/// Eye-line geometry for one face, in thumbnail pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct EyeGeometry {
    pub right_eye: (f32, f32),
    pub left_eye: (f32, f32),
    /// Pupil-to-pupil distance in pixels.
    pub interocular: f32,
    /// Roll of the eye line, radians (0 = level).
    pub angle: f32,
    /// Head turned far enough that only the nearer eye is trustworthy.
    pub profile: bool,
}

impl EyeGeometry {
    /// Build from YuNet's right-eye, left-eye and nose keypoints. Returns
    /// `None` when the eyes are too close together to classify reliably.
    pub fn from_keypoints(
        right_eye: (f32, f32),
        left_eye: (f32, f32),
        nose: (f32, f32),
    ) -> Option<Self> {
        let (dx, dy) = (left_eye.0 - right_eye.0, left_eye.1 - right_eye.1);
        let interocular = (dx * dx + dy * dy).sqrt();
        if !interocular.is_finite() || interocular < MIN_INTEROCULAR_PX {
            return None;
        }
        Some(Self {
            right_eye,
            left_eye,
            interocular,
            angle: dy.atan2(dx),
            profile: is_profile(right_eye, left_eye, nose),
        })
    }

    /// The same geometry in an image `factor` times larger (e.g. the detail
    /// image), re-checked against [`MIN_INTEROCULAR_PX`] at that size.
    pub fn scaled(&self, factor: f32) -> Option<Self> {
        let s = |(x, y): (f32, f32)| (x * factor, y * factor);
        let interocular = self.interocular * factor;
        (interocular.is_finite() && interocular >= MIN_INTEROCULAR_PX).then(|| Self {
            right_eye: s(self.right_eye),
            left_eye: s(self.left_eye),
            interocular,
            ..*self
        })
    }
}

/// Whether the head is turned far enough (nose keypoint well off the eyes'
/// midpoint along the eye line) that the far side of the face is
/// foreshortened. Scale-free, so it works at any eye distance.
pub fn is_profile(right_eye: (f32, f32), left_eye: (f32, f32), nose: (f32, f32)) -> bool {
    let (dx, dy) = (left_eye.0 - right_eye.0, left_eye.1 - right_eye.1);
    let d2 = dx * dx + dy * dy;
    if d2.is_nan() || d2 <= 1e-6 {
        return false;
    }
    let mid = ((right_eye.0 + left_eye.0) / 2.0, (right_eye.1 + left_eye.1) / 2.0);
    // Signed offset of the nose from the midpoint, projected on the eye line.
    let along = ((nose.0 - mid.0) * dx + (nose.1 - mid.1) * dy) / d2;
    along.abs() > PROFILE_OFFSET_RATIO
}

/// Fold per-eye open probabilities into one value for the face.
///
/// Frontal faces take the minimum — a photo where either eye is mid-blink is
/// the one to avoid. Turned heads take the maximum, because the far eye is
/// foreshortened or occluded and would otherwise read as "closed".
pub fn combine_eyes(right: f32, left: f32, profile: bool) -> f32 {
    let v = if profile { right.max(left) } else { right.min(left) };
    v.clamp(0.0, 1.0)
}

/// Resample an eye-aligned `EYE_INPUT_W × EYE_INPUT_H` patch centred on
/// `center` and append it to `out` as CHW planes of RGB in `[0, 1]`.
///
/// The patch is rotated by `angle` so a tilted head still yields a level eye,
/// and is `width` pixels wide in the source with the classifier's 24:40
/// aspect. Bilinear sampling with edge clamping, so eyes near the frame
/// border degrade gracefully instead of failing. Crops wider than the
/// classifier input (large faces, or eyes taken from the detail image) are
/// supersampled — each output pixel averages a grid of bilinear taps — so
/// lashes and specular highlights don't alias into noise.
pub fn sample_eye_patch(
    rgb: &RgbImage,
    center: (f32, f32),
    width: f32,
    angle: f32,
    out: &mut Vec<f32>,
) {
    let height = width * EYE_INPUT_H as f32 / EYE_INPUT_W as f32;
    let (sin, cos) = angle.sin_cos();
    let plane = EYE_INPUT_H * EYE_INPUT_W;
    let base = out.len();
    out.resize(base + 3 * plane, 0.0);
    // Taps per output pixel along each axis: one source pixel apart.
    let taps = (width / EYE_INPUT_W as f32).ceil().clamp(1.0, 6.0) as usize;
    let inv = 1.0 / (taps * taps) as f32;
    for j in 0..EYE_INPUT_H {
        for i in 0..EYE_INPUT_W {
            let mut acc = [0.0f32; 3];
            for tj in 0..taps {
                let fj = (j as f32 + (tj as f32 + 0.5) / taps as f32) / EYE_INPUT_H as f32;
                let v = (fj - 0.5) * height;
                for ti in 0..taps {
                    let fi = (i as f32 + (ti as f32 + 0.5) / taps as f32) / EYE_INPUT_W as f32;
                    let u = (fi - 0.5) * width;
                    let x = center.0 + u * cos - v * sin;
                    let y = center.1 + u * sin + v * cos;
                    let px = bilinear(rgb, x, y);
                    for k in 0..3 {
                        acc[k] += px[k];
                    }
                }
            }
            let idx = j * EYE_INPUT_W + i;
            for (c, value) in acc.iter().enumerate() {
                out[base + c * plane + idx] = value * inv / 255.0;
            }
        }
    }
}

/// Bilinear RGB sample at continuous coordinates (pixel `i` spans `[i, i+1)`).
fn bilinear(img: &RgbImage, x: f32, y: f32) -> [f32; 3] {
    let (w, h) = (img.width() as i64, img.height() as i64);
    if w == 0 || h == 0 {
        return [0.0; 3];
    }
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let (tx, ty) = (fx - x0, fy - y0);
    let clamp = |v: i64, max: i64| v.clamp(0, max - 1) as u32;
    let (x0, y0) = (x0 as i64, y0 as i64);
    let (xa, xb) = (clamp(x0, w), clamp(x0 + 1, w));
    let (ya, yb) = (clamp(y0, h), clamp(y0 + 1, h));
    let p = |xx: u32, yy: u32| img.get_pixel(xx, yy).0;
    let (a, b, c, d) = (p(xa, ya), p(xb, ya), p(xa, yb), p(xb, yb));
    let mut out = [0.0; 3];
    for k in 0..3 {
        let top = a[k] as f32 * (1.0 - tx) + b[k] as f32 * tx;
        let bot = c[k] as f32 * (1.0 - tx) + d[k] as f32 * tx;
        out[k] = top * (1.0 - ty) + bot * ty;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    /// Left half black, right half white.
    fn split_image() -> RgbImage {
        RgbImage::from_fn(100, 60, |x, _| if x < 50 { Rgb([0, 0, 0]) } else { Rgb([255, 255, 255]) })
    }

    fn sample(img: &RgbImage, angle: f32) -> Vec<f32> {
        let mut out = Vec::new();
        sample_eye_patch(img, (50.0, 30.0), 40.0, angle, &mut out);
        out
    }

    #[test]
    fn patch_has_chw_shape_and_unit_range() {
        let out = sample(&split_image(), 0.0);
        assert_eq!(out.len(), 3 * EYE_INPUT_H * EYE_INPUT_W);
        assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn patch_preserves_orientation_and_follows_roll() {
        let img = split_image();
        let row = EYE_INPUT_H / 2 * EYE_INPUT_W;
        let level = sample(&img, 0.0);
        assert!(level[row] < 0.05, "left edge should be black");
        assert!(level[row + EYE_INPUT_W - 1] > 0.95, "right edge should be white");
        // Rotating the sampling frame by 180° mirrors the patch.
        let flipped = sample(&img, std::f32::consts::PI);
        assert!(flipped[row] > 0.95 && flipped[row + EYE_INPUT_W - 1] < 0.05);
    }

    #[test]
    fn patch_clamps_at_image_border() {
        let img = RgbImage::from_pixel(10, 10, Rgb([200, 100, 50]));
        let mut out = Vec::new();
        sample_eye_patch(&img, (0.0, 0.0), 30.0, 0.3, &mut out);
        let plane = EYE_INPUT_H * EYE_INPUT_W;
        assert!(out[..plane].iter().all(|v| (v - 200.0 / 255.0).abs() < 1e-5));
        assert!(out[2 * plane..].iter().all(|v| (v - 50.0 / 255.0).abs() < 1e-5));
    }

    #[test]
    fn geometry_rejects_tiny_faces_and_flags_profiles() {
        assert!(EyeGeometry::from_keypoints((10.0, 10.0), (20.0, 10.0), (15.0, 15.0)).is_none());

        let frontal =
            EyeGeometry::from_keypoints((100.0, 100.0), (160.0, 100.0), (130.0, 130.0)).unwrap();
        assert!(!frontal.profile);
        assert!((frontal.interocular - 60.0).abs() < 1e-4);
        assert!(frontal.angle.abs() < 1e-6);

        // Nose shifted well toward one eye → head turned.
        let turned =
            EyeGeometry::from_keypoints((100.0, 100.0), (160.0, 100.0), (156.0, 130.0)).unwrap();
        assert!(turned.profile);
    }

    #[test]
    fn wide_crops_are_supersampled() {
        // 1-px vertical stripes: a 200 px crop squeezed to 40 columns would
        // alias to near-black/white with single taps; averaging lands mid-gray.
        let img = RgbImage::from_fn(400, 200, |x, _| {
            if x % 2 == 0 { Rgb([0, 0, 0]) } else { Rgb([255, 255, 255]) }
        });
        let mut out = Vec::new();
        sample_eye_patch(&img, (200.0, 100.0), 200.0, 0.0, &mut out);
        let plane = EYE_INPUT_H * EYE_INPUT_W;
        for v in &out[..plane] {
            assert!((v - 0.5).abs() < 0.15, "stripe average {v}");
        }
    }

    #[test]
    fn scaled_geometry_keeps_shape_and_rechecks_size() {
        let g = EyeGeometry::from_keypoints((100.0, 100.0), (160.0, 100.0), (130.0, 130.0)).unwrap();
        let big = g.scaled(2.5).unwrap();
        assert!((big.interocular - 150.0).abs() < 1e-3);
        assert_eq!(big.right_eye, (250.0, 250.0));
        assert_eq!(big.profile, g.profile);
        assert!(g.scaled(0.1).is_none());
        assert!(is_profile((100.0, 100.0), (160.0, 100.0), (156.0, 130.0)));
        assert!(!is_profile((1.0, 1.0), (1.0, 1.0), (5.0, 5.0)));
    }

    #[test]
    fn combine_uses_min_frontal_and_max_profile() {
        assert_eq!(combine_eyes(0.9, 0.1, false), 0.1);
        assert_eq!(combine_eyes(0.9, 0.1, true), 0.9);
    }
}
