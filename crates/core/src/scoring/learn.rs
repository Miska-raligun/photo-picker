//! Fitting the final-score blend to the user's own keep/drop decisions.
//!
//! Every reviewed contest (the frames of one burst, or the burst survivors of
//! one composition group) yields preferences: each photo the user kept beats
//! each photo of the same contest they dropped. A good weight vector scores
//! the kept photo higher. [`fit`] finds one by logistic regression on the
//! component differences, pulled toward the built-in weights so a handful of
//! decisions nudges the blend instead of replacing it, and projected back
//! onto non-negative weights that sum to 1.

use super::scene::FinalWeights;

/// The four blended components of one photo's score, in
/// `[tech, aesthetic, composition, face_bonus]` order.
pub type Components = [f32; 4];

/// "In contest `contest`, the user kept `better` over `worse`."
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Preference {
    /// Identifies the contest; cross-validation keeps a contest's
    /// preferences in one fold so they can't leak into their own test.
    pub contest: u64,
    pub better: Components,
    pub worse: Components,
}

impl Preference {
    fn diff(&self) -> Components {
        let mut d = [0.0; 4];
        for (k, v) in d.iter_mut().enumerate() {
            *v = self.better[k] - self.worse[k];
        }
        d
    }
}

/// Fewest preferences [`fit`] needs before it moves away from the prior.
pub const MIN_PREFERENCES: usize = 12;

/// Score differences between photos of one contest are small (a few
/// hundredths), so the logistic link is sharpened by this factor: a 0.1
/// weighted lead is then a confident ~73 % preference.
const SHARPNESS: f32 = 10.0;
/// Strength of the pull toward the prior, per preference-equivalent.
const PRIOR_WEIGHT: f32 = 6.0;

fn as_array(w: &FinalWeights) -> Components {
    [w.tech, w.aesthetic, w.composition, w.face_bonus]
}

fn from_array(a: Components) -> FinalWeights {
    FinalWeights { tech: a[0], aesthetic: a[1], composition: a[2], face_bonus: a[3] }
}

fn dot(a: &Components, b: &Components) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Share of preferences `w` orders the user's way (exact ties count half).
/// `None` without preferences.
pub fn pair_accuracy(prefs: &[Preference], w: &FinalWeights) -> Option<f32> {
    if prefs.is_empty() {
        return None;
    }
    let w = as_array(w);
    let hits: f32 = prefs
        .iter()
        .map(|p| {
            let margin = dot(&w, &p.diff());
            if margin > 1e-6 {
                1.0
            } else if margin < -1e-6 {
                0.0
            } else {
                0.5
            }
        })
        .sum();
    Some(hits / prefs.len() as f32)
}

/// Fit blend weights to `prefs`, regularized toward `prior`. Returns the
/// prior unchanged with fewer than [`MIN_PREFERENCES`]. Components the prior
/// gives no weight (e.g. the face bonus of landscape scenes) stay at zero.
pub fn fit(prefs: &[Preference], prior: FinalWeights) -> FinalWeights {
    let prior = prior.normalized_or(prior);
    if prefs.len() < MIN_PREFERENCES {
        return prior;
    }
    let p0 = as_array(&prior);
    let active: [bool; 4] = [p0[0] > 0.0, p0[1] > 0.0, p0[2] > 0.0, p0[3] > 0.0];
    let diffs: Vec<Components> = prefs.iter().map(Preference::diff).collect();
    let n = diffs.len() as f32;
    let lambda = PRIOR_WEIGHT / n;
    let mut w = p0;
    // Projected gradient descent; the objective is convex, so a fixed step
    // count from the prior converges well within the budget.
    let lr = 0.5;
    for _ in 0..800 {
        let mut grad = [0.0f32; 4];
        for d in &diffs {
            let z = SHARPNESS * dot(&w, d);
            // d/dw log(1 + e^{-z}) = -σ(-z) · SHARPNESS · d
            let s = 1.0 / (1.0 + z.exp());
            for k in 0..4 {
                grad[k] -= s * SHARPNESS * d[k] / n;
            }
        }
        for k in 0..4 {
            grad[k] += 2.0 * lambda * (w[k] - p0[k]);
            w[k] = if active[k] { (w[k] - lr * grad[k]).max(0.0) } else { 0.0 };
        }
    }
    from_array(w).normalized_or(prior)
}

/// Accuracy of [`fit`] on preferences it didn't see: contests are dealt into
/// `folds` folds, each fold scored with weights fitted on the others.
/// `None` when there are too few contests to hold any out.
pub fn cross_validated_accuracy(prefs: &[Preference], prior: FinalWeights, folds: usize) -> Option<f32> {
    let mut contests: Vec<u64> = prefs.iter().map(|p| p.contest).collect();
    contests.sort_unstable();
    contests.dedup();
    let folds = folds.min(contests.len());
    if folds < 2 {
        return None;
    }
    let fold_of = |c: u64| contests.binary_search(&c).map(|i| i % folds).unwrap_or(0);
    let mut hits = 0.0f32;
    let mut total = 0usize;
    for f in 0..folds {
        let (test, train): (Vec<Preference>, Vec<Preference>) =
            prefs.iter().partition(|p| fold_of(p.contest) == f);
        if test.is_empty() {
            continue;
        }
        let w = fit(&train, prior);
        hits += pair_accuracy(&test, &w).unwrap_or(0.0) * test.len() as f32;
        total += test.len();
    }
    (total > 0).then(|| hits / total as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prior() -> FinalWeights {
        FinalWeights { tech: 0.35, aesthetic: 0.55, composition: 0.10, face_bonus: 0.0 }
    }

    /// A user who keeps the technically better frame regardless of the
    /// aesthetic model's (anti-correlated) opinion.
    fn tech_first_prefs(n: usize) -> Vec<Preference> {
        (0..n)
            .map(|i| {
                let t = 0.05 + 0.01 * (i % 5) as f32;
                Preference {
                    contest: i as u64,
                    better: [0.7 + t, 0.5, 0.4, 0.0],
                    worse: [0.7, 0.5 + 0.8 * t, 0.4, 0.0],
                }
            })
            .collect()
    }

    #[test]
    fn too_few_preferences_keep_the_prior() {
        assert_eq!(fit(&tech_first_prefs(3), prior()), prior());
    }

    #[test]
    fn fitting_moves_weight_toward_what_the_user_rewards() {
        let prefs = tech_first_prefs(60);
        let before = pair_accuracy(&prefs, &prior()).unwrap();
        let w = fit(&prefs, prior());
        let after = pair_accuracy(&prefs, &w).unwrap();
        assert!(w.tech > prior().tech, "{w:?}");
        assert!(after > before, "before {before} after {after}");
        assert!((w.sum() - 1.0).abs() < 1e-4);
        assert_eq!(w.face_bonus, 0.0, "inactive component stays off");
        let cv = cross_validated_accuracy(&prefs, prior(), 5).unwrap();
        assert!(cv > before, "cv {cv} vs default {before}");
    }

    #[test]
    fn accuracy_counts_ties_as_half() {
        let p = Preference { contest: 0, better: [0.5; 4], worse: [0.5; 4] };
        assert_eq!(pair_accuracy(&[p], &prior()), Some(0.5));
        assert_eq!(pair_accuracy(&[], &prior()), None);
    }
}
