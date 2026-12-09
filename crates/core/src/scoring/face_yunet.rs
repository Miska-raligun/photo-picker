//! YuNet face detector backend (M3.5 real implementation).
//!
//! YuNet is a small (~230KB) anchor-free face detector from OpenCV's model zoo
//! (`opencv_zoo/face_detection_yunet_2023mar.onnx`, MIT). It outputs
//! per-stride classification, objectness, bbox, and 5-keypoint tensors at
//! strides 8/16/32 over a 640×640 input.
//!
//! Per-face signals derived from YuNet's bbox + 5 keypoints:
//! - **Eye-open**: the OCEC classifier (see [`super::eye_state`]) on eye
//!   crops aligned to the eye keypoints. Falls back to a Laplacian-energy
//!   heuristic when the model can't load or the face is too small.
//! - **Smile**: mouth-corner spread relative to interocular distance (frontal
//!   faces only — turned heads foreshorten the mouth unevenly).
//! - **Local sharpness**: noise-corrected Laplacian variance inside the face
//!   box.
//!
//! Detection runs on the thumbnail; when the pipeline also supplies a larger
//! detail image, face sharpness and the eye crops of small faces are taken
//! from it instead, so faces in group shots get a real eye-state verdict.

use super::eye_state::{
    combine_eyes, is_profile, sample_eye_patch, EyeGeometry, EYE_CROP_WIDTH_RATIO, EYE_INPUT_H,
    EYE_INPUT_W,
};
use super::face::{FaceBox, FaceDetector, FaceInfo};
use crate::error::{Error, Result};
use crate::models::cache::ensure_model;
use crate::models::pool::{default_size as default_pool_size, SessionPool};
use crate::models::registry::build_session;
use crate::models::{ExecutionProvider, ModelDescriptor};
use image::DynamicImage;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;

pub const YUNET_FACE: ModelDescriptor = ModelDescriptor {
    name: "yunet-face-2023mar",
    filename: "face_detection_yunet_2023mar.onnx",
    url: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    sha256_hex: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    size_bytes: 232_589,
};

/// OCEC "S" eye-state classifier (MIT): 24×40 RGB eye crop → P(open).
/// ~0.5 MB, F1 0.994 on its open/closed validation set.
pub const OCEC_EYE_STATE: ModelDescriptor = ModelDescriptor {
    name: "ocec-eye-state-s",
    filename: "ocec_s.onnx",
    url: "https://github.com/PINTO0309/OCEC/releases/download/onnx/ocec_s.onnx",
    sha256_hex: "9a346a08b256ad70725044cd2aa582858e108c6f45d42a9c3415afc604ba9b64",
    size_bytes: 494_914,
};

const INPUT_SIZE: u32 = 640;
const STRIDES: [u32; 3] = [8, 16, 32];
const SCORE_THRESHOLD: f32 = 0.6;
const NMS_IOU_THRESHOLD: f32 = 0.3;

pub struct YunetFaceDetector {
    sessions: SessionPool<Session>,
    /// OCEC eye-state sessions. `None` → Laplacian eye-open heuristic.
    eye_state: Option<SessionPool<Session>>,
}

impl YunetFaceDetector {
    /// Load a single session (back-compat for tests / callers that don't
    /// care about throughput). Prefer `load_pool` for pipeline use.
    pub fn load(ep: ExecutionProvider) -> Result<Self> {
        Self::load_pool(ep, 1)
    }

    /// Load `n` independent sessions into a pool. Each adds ~1 MB of RAM
    /// (YuNet is tiny). Falls back to a single session if `n == 0`.
    pub fn load_pool(ep: ExecutionProvider, n: usize) -> Result<Self> {
        let path = ensure_model(&YUNET_FACE)?;
        let n = n.max(1);
        let mut sessions = Vec::with_capacity(n);
        for _ in 0..n {
            sessions.push(build_session(&path, ep)?);
        }
        // The eye classifier is an enhancement, not a requirement: if it can't
        // be fetched (offline first run) or loaded, faces still get detected
        // and eye-open falls back to the heuristic.
        let eye_state = match load_eye_state_pool(ep, n) {
            Ok(pool) => {
                tracing::info!("OCEC eye-state classifier loaded");
                Some(pool)
            }
            Err(err) => {
                tracing::warn!(%err, "OCEC eye-state classifier unavailable; using eye-open heuristic");
                None
            }
        };
        Ok(Self {
            sessions: SessionPool::new(sessions),
            eye_state,
        })
    }

    /// Convenience: read the pool size from the env var.
    pub fn load_pool_from_env(ep: ExecutionProvider) -> Result<Self> {
        Self::load_pool(ep, default_pool_size())
    }
}

impl FaceDetector for YunetFaceDetector {
    fn detect(&self, thumb: &DynamicImage) -> FaceInfo {
        self.detect_with_detail(thumb, None)
    }

    fn detect_with_detail(&self, thumb: &DynamicImage, detail: Option<&DynamicImage>) -> FaceInfo {
        match self.detect_inner(thumb, detail) {
            Ok(faces) => faces,
            Err(err) => {
                tracing::warn!(%err, "yunet face detection failed");
                FaceInfo::default()
            }
        }
    }
}

/// Eye crops narrower than this many thumbnail pixels are taken from the
/// detail image when there is one (1.5× the classifier's input width).
const DETAIL_EYE_CROP_PX: f32 = EYE_INPUT_W as f32 * 1.5;

impl YunetFaceDetector {
    fn detect_inner(&self, thumb: &DynamicImage, detail: Option<&DynamicImage>) -> Result<FaceInfo> {
        let (tensor, meta) = preprocess(thumb);
        let input = Tensor::from_array(tensor)
            .map_err(|e| Error::Config(format!("yunet input: {e}")))?;

        // Run inference and copy the output tensors out before releasing the
        // session guard — the SessionOutputs borrows from the session.
        let stride_data: Vec<(u32, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
            self.sessions.with(|session| -> Result<_> {
                let outputs = session
                    .run(ort::inputs!["input" => input])
                    .map_err(|e| Error::Config(format!("yunet inference: {e}")))?;
                STRIDES
                    .iter()
                    .map(|&s| -> Result<_> {
                        Ok((
                            s,
                            read_f32_output(&outputs, &format!("cls_{s}"))?,
                            read_f32_output(&outputs, &format!("obj_{s}"))?,
                            read_f32_output(&outputs, &format!("bbox_{s}"))?,
                            read_f32_output(&outputs, &format!("kps_{s}"))?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()
            })?;

        let mut candidates: Vec<RawFace> = Vec::new();
        for (stride, cls, obj, bbox, kps) in &stride_data {
            decode_stride(*stride, cls, obj, bbox, kps, &mut candidates);
        }

        candidates.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let kept = nms(&candidates, NMS_IOU_THRESHOLD);

        let mut faces: Vec<FaceBox> = kept
            .iter()
            .map(|f| project_to_source(f, &meta))
            .collect();

        // Derive per-face signals from the projected bbox + keypoints.
        if !faces.is_empty() {
            let gray = thumb.to_luma8();
            // Detail image (if it is really larger): luma + its noise floor
            // for face sharpness; RGB lazily, only if a small face needs it.
            let detail = detail.filter(|d| d.width() > thumb.width());
            let detail_scale = detail.map(|d| d.width() as f32 / thumb.width().max(1) as f32);
            let detail_gray = detail.map(|d| {
                let g = d.to_luma8();
                let sigma = crate::scoring::noise::estimate_noise_sigma(&g);
                (g, sigma)
            });
            let mut detail_rgb: Option<image::RgbImage> = None;
            // Eye crops for the learned classifier, batched across all faces
            // so the whole photo costs one inference: (face index, profile).
            let mut eye_jobs: Vec<(usize, bool)> = Vec::new();
            let mut eye_batch: Vec<f32> = Vec::new();
            let rgb = self.eye_state.as_ref().map(|_| thumb.to_rgb8());
            let to_src = |(kx, ky): (f32, f32)| {
                ((kx - meta.pad_x as f32) / meta.scale, (ky - meta.pad_y as f32) / meta.scale)
            };
            let (tw, th) = (gray.width(), gray.height());
            for (face_idx, (f, raw)) in faces.iter_mut().zip(kept.iter()).enumerate() {
                // (a) bbox-local sharpness (group-normalized downstream),
                //     on the detail image when there is one.
                let bx = ((f.x * tw as f32) as u32).min(tw.saturating_sub(1));
                let by = ((f.y * th as f32) as u32).min(th.saturating_sub(1));
                let bw = ((f.w * tw as f32) as u32).min(tw - bx);
                let bh = ((f.h * th as f32) as u32).min(th - by);
                if bw >= 8 && bh >= 8 {
                    f.local_sharpness = Some(match &detail_gray {
                        Some((dg, sigma)) => {
                            let (dw, dh) = (dg.width() as f32, dg.height() as f32);
                            crate::scoring::sharpness::region_sharpness(
                                dg,
                                (f.x * dw) as u32,
                                (f.y * dh) as u32,
                                ((f.w * dw) as u32).max(3),
                                ((f.h * dh) as u32).max(3),
                                *sigma,
                            )
                        }
                        None => crate::scoring::sharpness::region_sharpness(&gray, bx, by, bw, bh, 0.0),
                    });
                }

                // (b) Project keypoints from 640×640 input space to source.
                let project = |kx: f32, ky: f32| -> Option<(u32, u32)> {
                    let sx = (kx - meta.pad_x as f32) / meta.scale;
                    let sy = (ky - meta.pad_y as f32) / meta.scale;
                    if sx < 0.0 || sy < 0.0 {
                        return None;
                    }
                    let sxu = (sx as u32).min(tw.saturating_sub(1));
                    let syu = (sy as u32).min(th.saturating_sub(1));
                    Some((sxu, syu))
                };
                let (re, le, rm, lm) = (
                    project(raw.kps[0].0, raw.kps[0].1),
                    project(raw.kps[1].0, raw.kps[1].1),
                    project(raw.kps[3].0, raw.kps[3].1),
                    project(raw.kps[4].0, raw.kps[4].1),
                );

                // (c) Eye-open fallback heuristic (overwritten by OCEC below
                //     when the classifier is loaded): Laplacian variance on small luma
                //     patches around each eye keypoint. Open eyes have far
                //     more high-frequency detail (lashes, iris, sclera
                //     boundary) than closed lids. tanh-normalize to [0,1]
                //     against an empirical baseline (~40 lap-var).
                let eye_patch = (bw / 8).clamp(8, 64);
                let crop_patch = |c: (u32, u32)| -> Option<image::GrayImage> {
                    let (cx, cy) = c;
                    let half = eye_patch / 2;
                    let x = cx.saturating_sub(half);
                    let y = cy.saturating_sub(half);
                    let w = eye_patch.min(tw - x);
                    let h = eye_patch.min(th - y);
                    if w < 4 || h < 4 {
                        return None;
                    }
                    Some(image::imageops::crop_imm(&gray, x, y, w, h).to_image())
                };
                if let (Some(re), Some(le)) = (re, le) {
                    if let (Some(re_img), Some(le_img)) = (crop_patch(re), crop_patch(le)) {
                        let rv = crate::scoring::sharpness::laplacian_variance(&re_img);
                        let lv = crate::scoring::sharpness::laplacian_variance(&le_img);
                        // Both eyes need to be open; min is more conservative
                        // than mean (a half-closed eye drops the score).
                        let avg = rv.min(lv);
                        f.eye_open_prob = Some((avg / 40.0).tanh().clamp(0.0, 1.0));
                    }
                }

                // (c') Queue both eyes for the OCEC classifier. Its result
                //      replaces the heuristic above after the batch runs.
                //      Small faces are cropped from the detail image, where
                //      their eyes span several times more pixels.
                let (re_src, le_src, nose_src) =
                    (to_src(raw.kps[0]), to_src(raw.kps[1]), to_src(raw.kps[2]));
                if let Some(rgb) = &rgb {
                    let thumb_geo = EyeGeometry::from_keypoints(re_src, le_src, nose_src);
                    let thumb_crop = {
                        let (dx, dy) = (le_src.0 - re_src.0, le_src.1 - re_src.1);
                        (dx * dx + dy * dy).sqrt() * EYE_CROP_WIDTH_RATIO
                    };
                    let from_detail = match (detail, detail_scale) {
                        (Some(d), Some(k)) if thumb_crop < DETAIL_EYE_CROP_PX => {
                            // Build the unscaled geometry without the size
                            // gate, then gate at detail resolution.
                            EyeGeometry::from_keypoints(
                                (re_src.0 * k, re_src.1 * k),
                                (le_src.0 * k, le_src.1 * k),
                                (nose_src.0 * k, nose_src.1 * k),
                            )
                            .map(|g| (g, d))
                        }
                        _ => None,
                    };
                    let job = match from_detail {
                        Some((g, d)) => {
                            let drgb = detail_rgb.get_or_insert_with(|| d.to_rgb8());
                            Some((g, &*drgb))
                        }
                        None => thumb_geo.map(|g| (g, rgb)),
                    };
                    if let Some((g, src)) = job {
                        let width = g.interocular * EYE_CROP_WIDTH_RATIO;
                        sample_eye_patch(src, g.right_eye, width, g.angle, &mut eye_batch);
                        sample_eye_patch(src, g.left_eye, width, g.angle, &mut eye_batch);
                        eye_jobs.push((face_idx, g.profile));
                    }
                }

                // (d) Smile heuristic: mouth-corner spread normalized by
                //     interocular distance. Neutral ≈ 0.6–0.7, smile ≈ 0.85+.
                //     Skipped for turned heads, where the far mouth corner
                //     and eye foreshorten unevenly and the ratio is noise.
                let frontal = !is_profile(re_src, le_src, nose_src);
                if let (true, Some((rex, rey)), Some((lex, ley)), Some((rmx, rmy)), Some((lmx, lmy))) =
                    (frontal, re, le, rm, lm)
                {
                    let inter = (((lex as f32 - rex as f32).powi(2)
                        + (ley as f32 - rey as f32).powi(2))
                        as f32)
                        .sqrt();
                    if inter > 8.0 {
                        let mouth = (((lmx as f32 - rmx as f32).powi(2)
                            + (lmy as f32 - rmy as f32).powi(2))
                            as f32)
                            .sqrt();
                        let ratio = mouth / inter;
                        // Centered sigmoid: ratio 0.6 → ~0.12, 0.8 → 0.5, 1.0 → ~0.88.
                        let smile = 1.0 / (1.0 + (-(ratio - 0.8) * 10.0).exp());
                        f.smile_prob = Some(smile.clamp(0.0, 1.0));
                    }
                }
            }

            if let (Some(pool), false) = (&self.eye_state, eye_jobs.is_empty()) {
                match classify_eyes(pool, eye_batch, eye_jobs.len() * 2) {
                    Ok(probs) => {
                        for (k, (face_idx, profile)) in eye_jobs.iter().enumerate() {
                            faces[*face_idx].eye_open_prob =
                                Some(combine_eyes(probs[2 * k], probs[2 * k + 1], *profile));
                        }
                    }
                    Err(err) => {
                        tracing::warn!(%err, "eye-state inference failed; keeping heuristic");
                    }
                }
            }
        }
        Ok(FaceInfo { faces })
    }
}

fn load_eye_state_pool(ep: ExecutionProvider, n: usize) -> Result<SessionPool<Session>> {
    let path = ensure_model(&OCEC_EYE_STATE)?;
    let sessions = (0..n.max(1))
        .map(|_| build_session(&path, ep))
        .collect::<Result<Vec<_>>>()?;
    Ok(SessionPool::new(sessions))
}

/// Run OCEC over `n` stacked CHW eye patches; returns P(open) per patch.
fn classify_eyes(pool: &SessionPool<Session>, batch: Vec<f32>, n: usize) -> Result<Vec<f32>> {
    let arr = Array4::from_shape_vec((n, 3, EYE_INPUT_H, EYE_INPUT_W), batch)
        .map_err(|e| Error::Config(format!("ocec input shape: {e}")))?;
    let input =
        Tensor::from_array(arr).map_err(|e| Error::Config(format!("ocec input: {e}")))?;
    let probs = pool.with(|session| -> Result<Vec<f32>> {
        let outputs = session
            .run(ort::inputs!["images" => input])
            .map_err(|e| Error::Config(format!("ocec inference: {e}")))?;
        let (_, data) = outputs["prob_open"]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Config(format!("ocec output: {e}")))?;
        Ok(data.to_vec())
    })?;
    if probs.len() != n {
        return Err(Error::Config(format!("ocec returned {} values for {n} eyes", probs.len())));
    }
    Ok(probs)
}

fn read_f32_output(
    outputs: &ort::session::SessionOutputs,
    name: &str,
) -> Result<Vec<f32>> {
    let (_, data) = outputs[name]
        .try_extract_tensor::<f32>()
        .map_err(|e| Error::Config(format!("yunet output {name}: {e}")))?;
    Ok(data.to_vec())
}

#[derive(Debug, Clone)]
struct RawFace {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
    /// 5 keypoints in 640×640 input pixel space.
    /// Order (per YuNet/InsightFace convention):
    ///   0: right eye, 1: left eye, 2: nose,
    ///   3: right mouth corner, 4: left mouth corner.
    kps: [(f32, f32); 5],
}

struct LetterboxMeta {
    src_w: u32,
    src_h: u32,
    /// Uniform scale src → input.
    scale: f32,
    /// Padding added in input pixel space.
    pad_x: u32,
    pad_y: u32,
}

/// Letterbox-resize to 640×640, convert to BGR float (raw 0-255), CHW layout.
fn preprocess(img: &DynamicImage) -> (Array4<f32>, LetterboxMeta) {
    let (src_w, src_h) = (img.width(), img.height());
    let scale = INPUT_SIZE as f32 / src_w.max(src_h) as f32;
    let new_w = ((src_w as f32 * scale).round() as u32).max(1);
    let new_h = ((src_h as f32 * scale).round() as u32).max(1);
    let resized = img.resize_exact(new_w, new_h, image::imageops::FilterType::Triangle);
    let pad_x = (INPUT_SIZE - new_w) / 2;
    let pad_y = (INPUT_SIZE - new_h) / 2;

    // Build the BGR letterboxed [1, 3, H, W] tensor in one pass. The active
    // region is a `new_w × new_h` crop padded by `pad_x`/`pad_y`; outside that
    // area the buffer stays zeroed (Array4::zeros). For 640×640 inputs this
    // avoids ~410k per-pixel `get_pixel` + 3D `arr[[..]]` index calls —
    // measurable on CPU.
    let rgb = resized.to_rgb8();
    let raw = rgb.as_raw(); // [R,G,B, R,G,B, ...]
    let isize_v = INPUT_SIZE as usize;
    let plane = isize_v * isize_v;
    let mut data = vec![0f32; 3 * plane];
    let new_w_us = new_w as usize;
    let new_h_us = new_h as usize;
    let row_stride_src = new_w_us * 3;
    let pad_x_us = pad_x as usize;
    let pad_y_us = pad_y as usize;
    // YuNet (per OpenCV's wrapper) consumes BGR pixel values 0-255 as f32.
    // CHW layout → plane 0 = B, plane 1 = G, plane 2 = R.
    for y in 0..new_h_us {
        let src = &raw[y * row_stride_src..(y + 1) * row_stride_src];
        let row_off = (pad_y_us + y) * isize_v + pad_x_us;
        let b_row = &mut data[row_off..row_off + new_w_us];
        for (i, b) in b_row.iter_mut().enumerate() {
            *b = src[i * 3 + 2] as f32;
        }
        let g_row = &mut data[plane + row_off..plane + row_off + new_w_us];
        for (i, g) in g_row.iter_mut().enumerate() {
            *g = src[i * 3 + 1] as f32;
        }
        let r_row = &mut data[2 * plane + row_off..2 * plane + row_off + new_w_us];
        for (i, r) in r_row.iter_mut().enumerate() {
            *r = src[i * 3] as f32;
        }
    }
    let arr = Array4::from_shape_vec((1, 3, isize_v, isize_v), data)
        .expect("shape matches data len");
    (
        arr,
        LetterboxMeta { src_w, src_h, scale, pad_x, pad_y },
    )
}

fn decode_stride(
    stride: u32,
    cls: &[f32],
    obj: &[f32],
    bbox: &[f32],
    kps: &[f32],
    out: &mut Vec<RawFace>,
) {
    let fm = (INPUT_SIZE / stride) as usize;
    // Guard against short tensors before the raw-offset indexing below. A
    // slice OOB here is a panic, not an Err — and it fires inside a rayon
    // worker where `detect`'s error→no-faces fallback can't catch it. Only
    // reachable with a model whose outputs don't match the pinned YuNet
    // shapes (corrupt download, swapped file), but that's exactly when we
    // want a warn + skip instead of taking down the whole scan.
    let cells = fm * fm;
    if cls.len() < cells || obj.len() < cells || bbox.len() < cells * 4 || kps.len() < cells * 10 {
        tracing::warn!(
            stride,
            expected = cells,
            cls = cls.len(),
            obj = obj.len(),
            bbox = bbox.len(),
            kps = kps.len(),
            "YuNet output tensor shorter than expected; skipping stride (model file mismatch?)"
        );
        return;
    }
    let s = stride as f32;
    for y in 0..fm {
        for x in 0..fm {
            let idx = y * fm + x;
            // OpenCV's reference impl does score = cls * obj (no sigmoid; the
            // model export already includes sigmoid activations).
            let score = cls[idx] * obj[idx];
            if score < SCORE_THRESHOLD {
                continue;
            }

            let cx = (x as f32 + 0.5) * s;
            let cy = (y as f32 + 0.5) * s;

            let l = bbox[idx * 4] * s;
            let t = bbox[idx * 4 + 1] * s;
            let r = bbox[idx * 4 + 2] * s;
            let b = bbox[idx * 4 + 3] * s;

            let mut kp_arr = [(0.0_f32, 0.0_f32); 5];
            for i in 0..5 {
                let dx = kps[idx * 10 + i * 2] * s;
                let dy = kps[idx * 10 + i * 2 + 1] * s;
                kp_arr[i] = (cx + dx, cy + dy);
            }

            out.push(RawFace {
                x1: cx - l,
                y1: cy - t,
                x2: cx + r,
                y2: cy + b,
                score,
                kps: kp_arr,
            });
        }
    }
}

fn nms(sorted: &[RawFace], iou_threshold: f32) -> Vec<RawFace> {
    let mut keep: Vec<RawFace> = Vec::new();
    'outer: for cand in sorted {
        for k in &keep {
            if iou(cand, k) > iou_threshold {
                continue 'outer;
            }
        }
        keep.push(cand.clone());
    }
    keep
}

fn iou(a: &RawFace, b: &RawFace) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let aarea = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let barea = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = aarea + barea - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Map a 640×640 input-pixel bbox back to a normalized [0,1] bbox over the
/// source thumbnail.
fn project_to_source(face: &RawFace, m: &LetterboxMeta) -> FaceBox {
    let undo = |v: f32, pad: u32| (v - pad as f32) / m.scale;
    let sx1 = undo(face.x1, m.pad_x).clamp(0.0, m.src_w as f32);
    let sy1 = undo(face.y1, m.pad_y).clamp(0.0, m.src_h as f32);
    let sx2 = undo(face.x2, m.pad_x).clamp(0.0, m.src_w as f32);
    let sy2 = undo(face.y2, m.pad_y).clamp(0.0, m.src_h as f32);
    let nw = m.src_w as f32;
    let nh = m.src_h as f32;
    FaceBox {
        x: (sx1 / nw).clamp(0.0, 1.0),
        y: (sy1 / nh).clamp(0.0, 1.0),
        w: ((sx2 - sx1) / nw).clamp(0.0, 1.0),
        h: ((sy2 - sy1) / nh).clamp(0.0, 1.0),
        eye_open_prob: None,
        smile_prob: None,
        local_sharpness: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression: a short output tensor (corrupt/mismatched model file) must
    /// be skipped with a warn, not panic with a slice OOB inside the rayon
    /// worker where `detect`'s Err fallback can't catch it.
    #[test]
    fn decode_stride_skips_short_tensors_instead_of_panicking() {
        let mut out = Vec::new();
        // stride 32 → fm = 20, cells = 400. Provide far fewer.
        decode_stride(32, &[0.9; 10], &[0.9; 10], &[0.5; 40], &[0.1; 100], &mut out);
        assert!(out.is_empty());

        // Sanity: a correctly-sized set decodes without panicking (all scores
        // below threshold → still empty, but the loop runs to completion).
        let cells = (INPUT_SIZE / 32) as usize * (INPUT_SIZE / 32) as usize;
        decode_stride(
            32,
            &vec![0.0; cells],
            &vec![0.0; cells],
            &vec![0.0; cells * 4],
            &vec![0.0; cells * 10],
            &mut out,
        );
        assert!(out.is_empty());
    }
}
