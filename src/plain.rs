// Added in rusty-media/tinyasr; not part of the original.
//! Only the recognizer, for a host that finds speech and makes lines by itself: one stretch of speech in, the pieces of
//! text that the model wrote out, each with its time and how sure the model is of it. No VAD, no sentence ends added.

use alloc::string::String;
use alloc::vec::Vec;

use crate::text::EOU_TOKEN;

/// A piece of text as the model writes it: "▁" in front starts a word.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub text: String,
    /// Seconds from the start of the audio.
    pub at: f32,
    /// How likely the model found it, 0 to 1.
    pub sure: f32,
}

/// The recognizer alone. Read-only once loaded.
pub struct Recognizer {
    asr: crate::model::Model,
    #[cfg(feature = "std")]
    exec: Option<alloc::sync::Arc<crate::par::Exec>>,
}

impl Recognizer {
    /// From an uncompressed .tzf.
    pub fn from_bytes(asr: &[u8]) -> Result<Recognizer, &'static str> {
        Ok(Recognizer {
            asr: crate::model::Model::from_bytes(asr)?,
            #[cfg(feature = "std")]
            exec: None,
        })
    }

    /// As [`crate::Models::set_threads`].
    #[cfg(feature = "std")]
    pub fn set_threads(&mut self, threads: usize) {
        self.exec = (threads > 1).then(|| alloc::sync::Arc::new(crate::par::Exec::Pool(crate::par::Pool::new(threads))));
    }

    /// What is said in `audio` (mono, 16 kHz, a sentence or a few: at most about 20 s), which is in `lang`.
    /// `beam`: 1 is greedy.
    pub fn hear(&self, audio: &[f32], lang: &str, beam: usize) -> Result<Vec<Piece>, String> {
        let codes: Vec<&str> = self.asr.langs.iter().map(|l| l.code.as_str()).collect();
        let lang = crate::one_lang(&codes, lang)?;
        let find = || self.asr.full(audio, lang, beam.max(1), false, None);
        #[cfg(feature = "std")]
        let tokens = crate::par::enter(self.exec.as_ref(), find);
        #[cfg(not(feature = "std"))]
        let tokens = find();
        crate::pool::clear();
        let piece = |id: u32| self.asr.pieces.get(id as usize).cloned().unwrap_or_default();
        let tokens = tokens.into_iter().filter(|t| t.id != EOU_TOKEN);
        Ok(tokens.map(|t| Piece { text: piece(t.id), at: t.frame as f32 * 0.04, sure: likely(t.logp) }).collect())
    }
}

fn likely(logp: f32) -> f32 {
    #[cfg(not(feature = "std"))]
    use crate::compat::F32Ext;
    logp.exp().clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_log_probability_becomes_a_share() {
        assert_eq!(super::likely(0.0), 1.0);
        assert!((super::likely(-0.6931472) - 0.5).abs() < 1e-4);
        assert_eq!(super::likely(0.1), 1.0);
    }
}
