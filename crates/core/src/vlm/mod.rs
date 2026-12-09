//! Vision-language model providers (M4.3).
//!
//! On demand — never by default — the pipeline can ship a composition group's
//! photos to a remote VLM and ask for a natural-language explanation of why
//! the kept picks beat the rejected ones. Two providers are bundled: OpenAI
//! (gpt-4o / gpt-4.1) and Anthropic (claude-opus / sonnet).
//!
//! All requests are synchronous (ureq under the hood). Callers in async
//! contexts (the axum server) should wrap calls in `tokio::task::spawn_blocking`.
//! API keys come from environment variables — never from disk.
//!
//! Cost discipline: per design decision #4, VLM calls happen only when a user
//! explicitly asks for an explanation (e.g. UI button), and results are
//! cacheable upstream so re-asking the same group costs nothing.

pub mod anthropic;
pub mod openai;
pub mod redact;

pub use anthropic::AnthropicProvider;
pub use openai::OpenAiProvider;
pub use redact::redact_secrets;

/// Send an HTTP request with one retry on transport errors and retryable
/// statuses (429 / 5xx). VLM "explain" is a user-initiated click — a
/// transient network blip or rate-limit hiccup shouldn't cost the user
/// their button press. One retry only: the caller's timeout is 180s, so a
/// second attempt already bounds worst-case latency at ~6 minutes.
pub(crate) fn send_with_retry<F>(
    provider: &str,
    mut send: F,
) -> std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error>
where
    F: FnMut() -> std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error>,
{
    const RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(2);
    match send() {
        Ok(resp) if is_retryable_status(resp.status().as_u16()) => {
            tracing::warn!(
                provider,
                status = resp.status().as_u16(),
                "vlm retryable status; retrying once"
            );
            std::thread::sleep(RETRY_DELAY);
            send()
        }
        Ok(resp) => Ok(resp),
        Err(e) => {
            tracing::warn!(
                provider,
                error = %redact_secrets(&e.to_string()),
                "vlm transport error; retrying once"
            );
            std::thread::sleep(RETRY_DELAY);
            send()
        }
    }
}

fn is_retryable_status(code: u16) -> bool {
    code == 429 || (500..=599).contains(&code)
}


use crate::error::Result;

/// A single image to include in a multimodal prompt.
#[derive(Debug, Clone)]
pub struct VlmImage {
    /// Pre-encoded JPEG bytes. The pipeline normally feeds in the 256px
    /// thumbnail produced for the HTML report.
    pub jpeg_bytes: Vec<u8>,
    /// Short label the VLM can refer to ("image 1", filename, etc.).
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct VlmRequest {
    pub system: Option<String>,
    pub user_prompt: String,
    pub images: Vec<VlmImage>,
    pub max_tokens: u32,
}

impl VlmRequest {
    pub fn new(user_prompt: impl Into<String>, images: Vec<VlmImage>) -> Self {
        Self {
            system: None,
            user_prompt: user_prompt.into(),
            images,
            max_tokens: 800,
        }
    }
    pub fn with_system(mut self, s: impl Into<String>) -> Self {
        self.system = Some(s.into());
        self
    }
    pub fn with_max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = n;
        self
    }
}

pub trait VlmProvider: Send + Sync {
    /// Provider name for telemetry / logs ("openai", "anthropic").
    fn name(&self) -> &str;
    /// Model identifier in use ("gpt-4o", "claude-opus-4-7", etc.).
    fn model(&self) -> &str;
    /// Synchronously send the request and return the assistant's text reply.
    fn complete(&self, req: &VlmRequest) -> Result<String>;
}

/// Build the rank-group prompt used by the Web UI.
///
/// `lang` is the user's UI language code ("en", "zh"). The model is told
/// nothing about the algorithm's pick so its ranking is independent — the
/// user compares the model's ordering against the algorithm's verdict to
/// spot disagreements. `keep_hint` is how many photos the algorithm kept;
/// the model may suggest more or fewer. The answer is JSON (see
/// [`parse_ranking`]), so the UI never has to scrape prose.
pub fn explain_group_prompt(scene: &str, keep_hint: usize, total: usize, lang: &str) -> String {
    let response_lang = match lang {
        "zh" => "Simplified Chinese (中文)",
        _ => "English",
    };
    format!(
        "I am sending you EXACTLY {total} photos from the same scene. They are labelled \
         Image 1 through Image {total} in attachment order. Scene type hint: {scene}.\n\n\
         TASK: Rank these {total} photos from best to worst as photographs, and say which \
         are worth keeping (usually about {keep_hint}; near-duplicates of a better frame are \
         not). Judge by what you actually observe in each image:\n\
         - Focus / sharpness on the main subject (zoom in on eyes and edges)\n\
         - Subject expression and pose (eyes open, natural expression for portraits)\n\
         - Motion blur from subject or camera shake\n\
         - Composition and framing\n\
         - Exposure (no clipped highlights or crushed shadows)\n\
         - Distracting elements (extras in frame, phones, lens flare)\n\n\
         Reply with ONLY a JSON object, no prose before or after, of this shape:\n\
         {{\"ranking\": [{{\"image\": 3, \"reason\": \"one concrete sentence about this photo\"}}, ...], \
         \"keep\": [3, 1], \"summary\": \"one or two sentences on what separates the best from the rest\"}}\n\n\
         RULES:\n\
         - `ranking` lists all {total} images exactly once, best first; `image` is the \
         attachment number.\n\
         - Reasons must cite things visible in that photo; do not invent images.\n\
         - Do NOT assume any prior labels — judge purely on visual evidence.\n\
         - Write `reason` and `summary` in {response_lang}; keep JSON keys in English."
    )
}

/// One photo in a model's ranking (1-based attachment number).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RankedImage {
    pub image: usize,
    #[serde(default)]
    pub reason: String,
}

/// A model's verdict on a group, as asked for by [`explain_group_prompt`].
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct VlmRanking {
    /// Best first; every image at most once.
    pub ranking: Vec<RankedImage>,
    /// Images worth keeping (subset of the ranked ones).
    #[serde(default)]
    pub keep: Vec<usize>,
    #[serde(default)]
    pub summary: Option<String>,
}

/// Parse a model reply into a ranking of images `1..=total`. Accepts the
/// JSON the prompt asks for (also inside a ```json fence or with chatter
/// around it) and, failing that, the older `Rank N (Image X): reason` lines.
/// Out-of-range and repeated images are dropped; `None` if nothing usable
/// remains.
pub fn parse_ranking(text: &str, total: usize) -> Option<VlmRanking> {
    let parsed = json_object(text)
        .and_then(|j| serde_json::from_str::<VlmRanking>(j).ok())
        .or_else(|| ranked_lines(text));
    let mut r = parsed?;
    let mut seen = std::collections::HashSet::new();
    r.ranking.retain(|x| (1..=total).contains(&x.image) && seen.insert(x.image));
    let ranked: std::collections::HashSet<usize> = r.ranking.iter().map(|x| x.image).collect();
    let mut kept = std::collections::HashSet::new();
    r.keep.retain(|i| ranked.contains(i) && kept.insert(*i));
    r.summary = r.summary.filter(|s| !s.trim().is_empty());
    (!r.ranking.is_empty()).then_some(r)
}

/// The outermost `{ … }` span of `text`, if any.
fn json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    (end > start).then(|| &text[start..=end])
}

/// Fallback for prose answers: lines like `Rank 2 (Image 5): reason`
/// (also `**Rank 2 (Image 5)** — reason`, `排名 2 (Image 5): …`).
fn ranked_lines(text: &str) -> Option<VlmRanking> {
    let mut rows: Vec<(usize, RankedImage)> = Vec::new();
    for line in text.lines() {
        let lower = line.to_lowercase();
        let Some(img_at) = lower.find("image") else { continue };
        let rank = first_number(&lower[..img_at]);
        let image = first_number(&lower[img_at + "image".len()..]);
        let (Some(rank), Some(image)) = (rank, image) else { continue };
        let reason = line
            .find([':', '—', '–'])
            .map(|i| line[i..].trim_start_matches([':', '—', '–', ' ', '*', '_']).trim())
            .unwrap_or("")
            .trim_end_matches(['*', '_'])
            .to_string();
        rows.push((rank, RankedImage { image, reason }));
    }
    if rows.is_empty() {
        return None;
    }
    rows.sort_by_key(|(rank, _)| *rank);
    Some(VlmRanking { ranking: rows.into_iter().map(|(_, r)| r).collect(), keep: Vec::new(), summary: None })
}

fn first_number(s: &str) -> Option<usize> {
    let start = s.find(|c: char| c.is_ascii_digit())?;
    let digits: String = s[start..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fenced_json_and_drops_bad_entries() {
        let text = "Here you go:\n```json\n{\"ranking\": [{\"image\": 2, \"reason\": \"sharp eyes\"}, \
                    {\"image\": 9, \"reason\": \"no such image\"}, {\"image\": 1, \"reason\": \"blurred\"}, \
                    {\"image\": 2, \"reason\": \"dup\"}], \"keep\": [2, 7], \"summary\": \"2 is sharper\"}\n```";
        let r = parse_ranking(text, 3).unwrap();
        assert_eq!(r.ranking.iter().map(|x| x.image).collect::<Vec<_>>(), vec![2, 1]);
        assert_eq!(r.ranking[0].reason, "sharp eyes");
        assert_eq!(r.keep, vec![2]);
        assert_eq!(r.summary.as_deref(), Some("2 is sharper"));
    }

    #[test]
    fn falls_back_to_rank_lines() {
        let text = "**Rank 2 (Image 1)** — soft focus\nRank 1 (Image 3): crisp, eyes open\n排名 3 (Image 2): 闭眼";
        let r = parse_ranking(text, 3).unwrap();
        assert_eq!(r.ranking.iter().map(|x| x.image).collect::<Vec<_>>(), vec![3, 1, 2]);
        assert_eq!(r.ranking[0].reason, "crisp, eyes open");
        assert_eq!(r.ranking[1].reason, "soft focus");
        assert!(r.keep.is_empty());
    }

    #[test]
    fn unusable_replies_are_none() {
        assert!(parse_ranking("I can't see the images.", 3).is_none());
        assert!(parse_ranking("{\"ranking\": []}", 3).is_none());
    }
}
