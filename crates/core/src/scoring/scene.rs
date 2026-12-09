//! Scene detection (portrait / landscape / mixed) → per-scene weight selection.
//!
//! Driven by face presence/size per design decision #2:
//! ```text
//! N ≥ 1 ∧ A ≥ 5%  → Portrait
//! N == 0          → Landscape
//! otherwise       → Mixed
//! ```
//!
//! Two weight *profiles* exist, one per selection contest:
//!
//! - [`ScoreProfile::Burst`] ranks the frames of one burst (Stage A, K1).
//!   Those frames share subject, framing and light, so what separates them is
//!   focus, motion blur, blinks and expression — tech and face quality. The
//!   aesthetic and composition scores of near-identical frames differ mostly
//!   by model noise, so they only break ties.
//! - [`ScoreProfile::Composition`] ranks the burst survivors of one
//!   composition group (Stage B, K2), which can come from different moments:
//!   there the learned aesthetic carries real information.

use super::FaceInfo;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scene {
    Portrait,
    Landscape,
    Mixed,
}

pub const PORTRAIT_AREA_THRESHOLD: f32 = 0.05;
/// Below this face area we treat the photo as Mixed for the discrete label.
/// Between `SOFT_PORTRAIT_AREA_MIN` and `PORTRAIT_AREA_THRESHOLD` the
/// graded-weights path linearly interpolates between Mixed and Portrait so
/// a 3 %-area face doesn't sit at the same weighting as a 0.5 % one.
pub const SOFT_PORTRAIT_AREA_MIN: f32 = 0.02;

pub fn classify_scene(face: &FaceInfo) -> Scene {
    let n = face.count();
    let a = face.max_area_ratio();
    if n >= 1 && a >= PORTRAIT_AREA_THRESHOLD {
        Scene::Portrait
    } else if n == 0 {
        Scene::Landscape
    } else {
        Scene::Mixed
    }
}

/// Which selection contest a [`super::FinalScore`] was computed for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreProfile {
    /// Stage B: burst survivors of one composition group.
    #[default]
    Composition,
    /// Stage A: the frames of one burst.
    Burst,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FinalWeights {
    pub tech: f32,
    pub aesthetic: f32,
    pub composition: f32,
    pub face_bonus: f32,
}

impl FinalWeights {
    /// Built-in composition-profile weights for a discrete scene (see
    /// [`SceneWeights::default_composition`]).
    pub fn for_scene(s: Scene) -> Self {
        SceneWeights::default_composition().for_scene(s)
    }

    /// Built-in composition-profile weights graded by face area (see
    /// [`SceneWeights::for_face`]).
    pub fn for_face(face: &FaceInfo) -> Self {
        SceneWeights::default_composition().for_face(face)
    }

    pub fn sum(&self) -> f32 {
        self.tech + self.aesthetic + self.composition + self.face_bonus
    }

    /// Clamp each weight to `≥ 0` and rescale so they sum to 1. Weights that
    /// are all zero (or not finite) fall back to `fallback`.
    pub fn normalized_or(self, fallback: Self) -> Self {
        let c = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        let w = Self {
            tech: c(self.tech),
            aesthetic: c(self.aesthetic),
            composition: c(self.composition),
            face_bonus: c(self.face_bonus),
        };
        let s = w.sum();
        if s <= 1e-6 {
            return fallback;
        }
        Self {
            tech: w.tech / s,
            aesthetic: w.aesthetic / s,
            composition: w.composition / s,
            face_bonus: w.face_bonus / s,
        }
    }

    fn lerp(a: Self, b: Self, t: f32) -> Self {
        Self {
            tech: a.tech + t * (b.tech - a.tech),
            aesthetic: a.aesthetic + t * (b.aesthetic - a.aesthetic),
            composition: a.composition + t * (b.composition - a.composition),
            face_bonus: a.face_bonus + t * (b.face_bonus - a.face_bonus),
        }
    }
}

/// One profile's weights, per scene.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SceneWeights {
    pub portrait: FinalWeights,
    pub landscape: FinalWeights,
    pub mixed: FinalWeights,
}

impl SceneWeights {
    /// Stage B defaults. Composition carries only 0.10 everywhere: the
    /// heuristic composition scorer locates the "subject" from Laplacian hot
    /// spots, so motion blur or noise between two frames of the same shot
    /// can swing it from 0.24 to 0.59 and flip the pick on its own. The freed
    /// weight goes to the learned aesthetic score, which already reflects
    /// framing as people judge it.
    pub fn default_composition() -> Self {
        Self {
            portrait: FinalWeights { tech: 0.30, aesthetic: 0.25, composition: 0.10, face_bonus: 0.35 },
            landscape: FinalWeights { tech: 0.35, aesthetic: 0.55, composition: 0.10, face_bonus: 0.00 },
            mixed: FinalWeights { tech: 0.32, aesthetic: 0.40, composition: 0.10, face_bonus: 0.18 },
        }
    }

    /// Stage A defaults: frames of one burst. Tech (driven by the
    /// subject-sharpness term — exposure, white balance and noise barely move
    /// within a burst) and face quality (blinks, expression, face focus)
    /// decide; aesthetic and composition are tie-breakers.
    pub fn default_burst() -> Self {
        Self {
            portrait: FinalWeights { tech: 0.45, aesthetic: 0.08, composition: 0.02, face_bonus: 0.45 },
            landscape: FinalWeights { tech: 0.85, aesthetic: 0.12, composition: 0.03, face_bonus: 0.00 },
            mixed: FinalWeights { tech: 0.62, aesthetic: 0.10, composition: 0.03, face_bonus: 0.25 },
        }
    }

    pub fn for_scene(&self, s: Scene) -> FinalWeights {
        match s {
            Scene::Portrait => self.portrait,
            Scene::Landscape => self.landscape,
            Scene::Mixed => self.mixed,
        }
    }

    /// Graded weights driven by actual face presence/area. Avoids the hard
    /// 5 % cliff in `classify_scene`: faces between 2 % and 5 % of the frame
    /// get weights interpolated between Mixed and Portrait. Outside that
    /// band behaves the same as `for_scene(classify_scene(face))`.
    pub fn for_face(&self, face: &FaceInfo) -> FinalWeights {
        let n = face.count();
        if n == 0 {
            return self.landscape;
        }
        let a = face.max_area_ratio();
        if a >= PORTRAIT_AREA_THRESHOLD {
            return self.portrait;
        }
        if a <= SOFT_PORTRAIT_AREA_MIN {
            return self.mixed;
        }
        // Linear blend Mixed → Portrait across [SOFT_PORTRAIT_AREA_MIN,
        // PORTRAIT_AREA_THRESHOLD]. t=0 → Mixed, t=1 → Portrait.
        let t = (a - SOFT_PORTRAIT_AREA_MIN) / (PORTRAIT_AREA_THRESHOLD - SOFT_PORTRAIT_AREA_MIN);
        FinalWeights::lerp(self.mixed, self.portrait, t)
    }

    /// Every scene's weights normalized (see [`FinalWeights::normalized_or`]),
    /// falling back to `fallback`'s weights scene by scene.
    pub fn normalized_or(self, fallback: Self) -> Self {
        Self {
            portrait: self.portrait.normalized_or(fallback.portrait),
            landscape: self.landscape.normalized_or(fallback.landscape),
            mixed: self.mixed.normalized_or(fallback.mixed),
        }
    }
}

/// The complete set of final-score weights selection uses: one
/// [`SceneWeights`] per [`ScoreProfile`]. `Default` is the built-in set;
/// weights learned from the user's own keep/drop decisions replace it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScoringWeights {
    pub composition: SceneWeights,
    pub burst: SceneWeights,
}

impl Default for ScoringWeights {
    fn default() -> Self {
        Self {
            composition: SceneWeights::default_composition(),
            burst: SceneWeights::default_burst(),
        }
    }
}

impl ScoringWeights {
    pub fn profile(&self, p: ScoreProfile) -> &SceneWeights {
        match p {
            ScoreProfile::Composition => &self.composition,
            ScoreProfile::Burst => &self.burst,
        }
    }

    /// Normalize every weight vector, replacing unusable ones with defaults.
    pub fn sanitized(self) -> Self {
        let d = Self::default();
        Self {
            composition: self.composition.normalized_or(d.composition),
            burst: self.burst.normalized_or(d.burst),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::FaceBox;

    fn face(area: f32) -> FaceBox {
        let s = area.sqrt();
        FaceBox { x: 0.5 - s / 2.0, y: 0.5 - s / 2.0, w: s, h: s,
                  eye_open_prob: None, smile_prob: None, local_sharpness: None }
    }

    #[test]
    fn no_face_is_landscape() {
        assert_eq!(classify_scene(&FaceInfo::default()), Scene::Landscape);
    }

    #[test]
    fn large_face_is_portrait() {
        let fi = FaceInfo { faces: vec![face(0.25)] };
        assert_eq!(classify_scene(&fi), Scene::Portrait);
    }

    #[test]
    fn tiny_face_is_mixed() {
        let fi = FaceInfo { faces: vec![face(0.01)] };
        assert_eq!(classify_scene(&fi), Scene::Mixed);
    }

    #[test]
    fn soft_portrait_band_interpolates() {
        let mixed = FinalWeights::for_scene(Scene::Mixed);
        let portrait = FinalWeights::for_scene(Scene::Portrait);
        // Mid-band ≈ halfway between Mixed and Portrait.
        let fi = FaceInfo { faces: vec![face(0.035)] };
        let w = FinalWeights::for_face(&fi);
        let mid_fb = (mixed.face_bonus + portrait.face_bonus) / 2.0;
        assert!(
            (w.face_bonus - mid_fb).abs() < 0.01,
            "expected ~{} got {}",
            mid_fb,
            w.face_bonus
        );
        // Outside band: matches discrete weights.
        let small = FinalWeights::for_face(&FaceInfo { faces: vec![face(0.01)] });
        assert_eq!(small.face_bonus, mixed.face_bonus);
        let big = FinalWeights::for_face(&FaceInfo { faces: vec![face(0.20)] });
        assert_eq!(big.face_bonus, portrait.face_bonus);
    }

    #[test]
    fn built_in_profiles_sum_to_one() {
        let w = ScoringWeights::default();
        for sw in [w.composition, w.burst] {
            for fw in [sw.portrait, sw.landscape, sw.mixed] {
                assert!((fw.sum() - 1.0).abs() < 1e-5, "{fw:?}");
            }
        }
    }

    #[test]
    fn burst_profile_leans_on_tech_and_faces() {
        let w = ScoringWeights::default();
        for s in [Scene::Portrait, Scene::Landscape, Scene::Mixed] {
            let b = w.burst.for_scene(s);
            let c = w.composition.for_scene(s);
            assert!(b.aesthetic < c.aesthetic && b.tech > c.tech, "{s:?}");
        }
    }

    #[test]
    fn sanitizing_rescales_and_replaces_degenerate_weights() {
        let mut w = ScoringWeights::default();
        w.composition.portrait = FinalWeights { tech: 2.0, aesthetic: 2.0, composition: 0.0, face_bonus: -1.0 };
        w.burst.landscape = FinalWeights { tech: 0.0, aesthetic: 0.0, composition: 0.0, face_bonus: f32::NAN };
        let s = w.sanitized();
        assert!((s.composition.portrait.tech - 0.5).abs() < 1e-6);
        assert_eq!(s.composition.portrait.face_bonus, 0.0);
        assert_eq!(s.burst.landscape, SceneWeights::default_burst().landscape);
    }
}
