//! Background summarizer: distills recent conversation turns into a durable
//! memory entry (SPEC.md §5.1, §5.2, EPIC 10.4).
//!
//! This sits off the main turn loop on purpose — the orchestrator (EPIC
//! 8.1) drives real-time chat, and running an extra LLM round-trip plus a
//! blocking SQLite write on that path would add latency to every spoken
//! turn for no benefit the user notices immediately. [`summarize_session`]
//! is a plain async function with no dependency on the orchestrator; wiring
//! it into a periodic/idle trigger is later work (EPIC 8.1/10.6), out of
//! scope here.
//!
//! ## Blocking I/O: caller spawns, this module doesn't `spawn_blocking`
//!
//! [`HistoryStore::turns_after`] and [`crate::memory::store_summary`] are
//! synchronous rusqlite calls — normally exactly what
//! [`tokio::task::spawn_blocking`] is for. That doesn't fit here: this
//! function's second argument is `&mut dyn EmbeddingPipeline`, a borrow
//! with this call's lifetime, and `spawn_blocking`'s closure must be
//! `'static`. Making the pipeline `'static` (an owned `Arc`/`Box`) would
//! ripple that requirement into every other `store_summary` caller for no
//! reason specific to summarization.
//!
//! Instead, [`summarize_session`] is documented as blocking-inside-async
//! and the *caller* is responsible for running it on its own
//! `tokio::spawn`ed task (this is the "off the main loop" requirement from
//! the issue) rather than `.await`ing it inline on a worker thread shared
//! with latency-sensitive work like STT/TTS. This matches how
//! `HistoryStore::log_turn`'s own doc comment already puts the
//! spawn-or-spawn_blocking choice on the caller.
//!
//! ## Idempotence: the per-session watermark
//!
//! This module is meant to be called repeatedly (a timer or idle trigger,
//! EPIC 10.6), so a run must never distill turns a previous run already
//! stored — otherwise the memory index fills with near-duplicate summaries
//! of the same few turns and retrieval crowds out genuinely different
//! memories. The store keeps a per-session watermark: the highest
//! `turns.id` a completed run summarized
//! ([`HistoryStore::summary_watermark`]). Each run reads only turns after
//! it ([`HistoryStore::turns_after`]) and advances it only in the same
//! transaction that stores the memory ([`crate::memory::store_summary`]),
//! so a failed store retries the same turns on the next run instead of
//! losing them, and a successful one re-reads nothing.

use crate::embedding::EmbeddingPipeline;
use crate::engine::EngineError;
use crate::history::{HistoryError, HistoryStore, TurnRecord};
use crate::llm::{ChatEvent, ChatRequest, LlmEngine, Message, Role, Trust};
use crate::memory::{store_summary, MemoryError};

use async_trait::async_trait;
use futures::StreamExt;

/// Errors from running the summarization step itself (as opposed to the
/// storage step, see [`SummarizerError`]).
#[derive(Debug, thiserror::Error)]
pub enum SummarizeError {
    /// The backend errored mid-stream, or the stream never opened.
    #[error("LLM backend error while summarizing: {0}")]
    Engine(#[from] EngineError),
}

/// Errors from [`summarize_session`] end-to-end.
#[derive(Debug, thiserror::Error)]
pub enum SummarizerError {
    /// Reading recent turns failed.
    #[error(transparent)]
    History(#[from] HistoryError),
    /// Distilling the turns into a summary failed.
    #[error(transparent)]
    Summarize(#[from] SummarizeError),
    /// Embedding or storing the resulting memory failed.
    #[error(transparent)]
    Memory(#[from] MemoryError),
}

/// Turns a run of conversation turns into a short standing-fact summary.
///
/// A trait rather than calling [`LlmEngine`] directly so tests can stub the
/// distillation step without a real model backend (see
/// [`LlmSummarizer`] for the real implementation, and this module's tests
/// for the fake used elsewhere in this crate for `LlmEngine` itself,
/// e.g. `crate::llm::guard`'s `RecordingEngine`).
#[async_trait]
pub trait Summarizer {
    /// Distills `turns` (oldest first, as returned by
    /// [`HistoryStore::turns_after`]) into one summary string.
    ///
    /// Never sees provenance: taint derivation is [`derive_provenance`]'s
    /// job, kept entirely separate from the text of the summary so it
    /// can't be swayed by anything the LLM writes.
    async fn summarize(&self, turns: &[TurnRecord]) -> Result<String, SummarizeError>;
}

/// Real [`Summarizer`] backed by any [`LlmEngine`] — the production path.
///
/// Asks the model to distill the given turns into a short, standing fact
/// or summary, then collects [`ChatEvent::TextDelta`] chunks from the
/// response stream into one `String`. Tool calls are not expected for this
/// prompt, so [`ChatEvent::ToolCallDelta`]/[`ChatEvent::ToolCallDone`]
/// events are ignored rather than treated as an error — a backend that
/// ignores the empty `tools` list and calls one anyway shouldn't crash
/// summarization, it should just contribute nothing to the summary text.
pub struct LlmSummarizer<E> {
    engine: E,
    max_tokens: u32,
}

impl<E: LlmEngine> LlmSummarizer<E> {
    /// Wraps `engine`, capping the summary response at `max_tokens` —
    /// summaries are meant to be short standing facts, not full
    /// transcripts, so this is deliberately small relative to
    /// `[llm].max_tokens_per_turn`.
    pub fn new(engine: E, max_tokens: u32) -> Self {
        Self { engine, max_tokens }
    }
}

/// Renders `turns` as `role: text` lines for the summarization prompt.
fn render_turns(turns: &[TurnRecord]) -> String {
    turns
        .iter()
        .map(|t| format!("{}: {}", t.role, t.text))
        .collect::<Vec<_>>()
        .join("\n")
}

const SUMMARIZE_SYSTEM_PROMPT: &str = "You distill a conversation excerpt into one short, \
standing fact or summary worth remembering long-term. Respond with only the distilled \
fact/summary text, no preamble, no quotes, no bullet points.";

#[async_trait]
impl<E: LlmEngine + Send + Sync> Summarizer for LlmSummarizer<E> {
    async fn summarize(&self, turns: &[TurnRecord]) -> Result<String, SummarizeError> {
        let request = ChatRequest {
            messages: vec![
                Message::new(Role::System, SUMMARIZE_SYSTEM_PROMPT),
                Message::new(Role::User, render_turns(turns)),
            ],
            tools: Vec::new(),
            max_tokens: self.max_tokens,
        };

        let mut stream = self.engine.chat(request).await;
        let mut summary = String::new();
        while let Some(event) = stream.next().await {
            if let ChatEvent::TextDelta(chunk) = event? {
                summary.push_str(&chunk);
            }
        }
        Ok(summary)
    }
}

/// Minimum number of new (not-yet-summarized) turns before a run is
/// worth an LLM round trip plus an embedding.
///
/// One is the practical floor the watermark alone would give (zero new
/// turns means nothing to do), but a lone straggler turn — a half-typed
/// "ok", an interrupted fragment — distills into a memory that says
/// almost nothing while still costing a full round trip on every tick.
/// Requiring two means at least one exchange accumulated; the skipped
/// turn stays pending (the watermark does not advance) and joins the next
/// run's batch.
pub const MIN_NEW_TURNS: usize = 2;

/// Derives the memory entry's provenance from the [`Trust`] of the turns it
/// was distilled from (SPEC.md §5.1).
///
/// The rule, in priority order:
/// 1. Any source turn is [`Trust::ToolUntrusted`] → the result is
///    [`Trust::ToolUntrusted`], unconditionally. This is the load-bearing
///    rule: an LLM summary can freely blend a `ToolUntrusted` turn's
///    content into fluent prose that reads exactly like a trusted fact,
///    and once written to memory that text gets re-injected into future
///    system prompts (EPIC 10.5) — laundering its taint away here would
///    turn a one-off untrusted tool/web response into a persistent,
///    repeatedly-injected prompt-injection vector. Nothing overrides this,
///    not even a majority of `User` turns in the same batch.
/// 2. Otherwise, any source turn is [`Trust::User`] → [`Trust::User`]: a
///    user-originated fact is the most valuable of the two remaining tags,
///    so a summary blending user and assistant turns keeps the stronger
///    one.
/// 3. Otherwise (every turn is [`Trust::Assistant`]) → [`Trust::Assistant`].
///
/// An empty slice falls through to [`Trust::Assistant`] as an arbitrary but
/// harmless default; [`summarize_session`] never actually calls this with
/// an empty slice since it returns early before reaching this point.
pub fn derive_provenance(turns: &[TurnRecord]) -> Trust {
    if turns.iter().any(|t| t.provenance == Trust::ToolUntrusted) {
        Trust::ToolUntrusted
    } else if turns.iter().any(|t| t.provenance == Trust::User) {
        Trust::User
    } else {
        Trust::Assistant
    }
}

/// Reads the turns of `session_id` that are new since its summarizer
/// watermark — the "what still needs summarizing" step shared by
/// [`summarize_session`] and any caller that has to interleave the
/// embedding pipeline with other work (the chat loop's background
/// summarizer locks its embedding mutex for only the store step, so it
/// composes [`pending_turns`], `summarizer.summarize`, [`store_summary`]
/// itself instead of awaiting [`summarize_session`], which holds
/// `&mut dyn EmbeddingPipeline` across its own await).
///
/// Returns `Ok(None)` when a run should be skipped: no new turns exist
/// yet (nothing to distill — not an error, same as the empty-history case
/// [`summarize_session`] has always returned `Ok(None)` for), or fewer
/// than [`MIN_NEW_TURNS`] have accumulated, where an LLM round trip plus
/// an embedding would cost more than the single straggler turn is worth.
/// The skipped turns are not lost: the watermark only advances on a
/// completed store, so the next call sees them again.
///
/// `limit` (the caller's usual batch size) caps how many turns one run
/// distills; it never drops turns, because the watermark this run lands
/// makes the next resume from exactly where this one stopped.
pub fn pending_turns(
    store: &HistoryStore,
    session_id: &str,
    limit: usize,
) -> Result<Option<Vec<TurnRecord>>, SummarizerError> {
    let watermark = store.summary_watermark(session_id)?.unwrap_or(0);
    let turns = store.turns_after(session_id, watermark, limit)?;
    if turns.len() < MIN_NEW_TURNS {
        return Ok(None);
    }
    Ok(Some(turns))
}

/// Distills `session_id`'s pending turns (its newest run of turns since
/// the stored watermark, at most `limit` per call, see [`pending_turns`])
/// with `summarizer` and stores the result as a new long-term memory via
/// [`crate::memory::store_summary`] — the EPIC 10.4 background
/// summarizer, made safe to run on every tick of a periodic/idle trigger
/// by [`pending_turns`]' watermark cursor: each run distills only turns
/// no completed run has distilled before.
///
/// Returns `Ok(None)` (not an error) when there is nothing worth running
/// over — the session has produced no history, or too few new turns have
/// accumulated (see [`pending_turns`]). Neither is a failure. Otherwise
/// returns `Ok(Some(id))` for the newly inserted memory row. A store
/// failure surfaces as an error and leaves the watermark untouched, so
/// the caller's next run retries those same turns rather than skipping
/// them.
///
/// See this module's doc comment for why the blocking `turns_after`/
/// `store_summary` calls inside this `async fn` are the caller's
/// responsibility to isolate (run this whole function via `tokio::spawn`),
/// rather than this function wrapping them in `spawn_blocking` itself.
pub async fn summarize_session(
    store: &HistoryStore,
    pipeline: &mut dyn EmbeddingPipeline,
    summarizer: &(impl Summarizer + Sync),
    session_id: &str,
    limit: usize,
    created_at_ms: i64,
) -> Result<Option<i64>, SummarizerError> {
    let Some(turns) = pending_turns(store, session_id, limit)? else {
        return Ok(None);
    };
    // `pending_turns` only returns non-empty batches (it skips anything
    // shorter than MIN_NEW_TURNS), so this cannot be None; `expect` keeps
    // the invariant local instead of silently passing 0 (an id no turn
    // can hold) if a future edit to `pending_turns` breaks it.
    let last_turn_id = turns
        .last()
        .expect("pending_turns returns only batches of at least MIN_NEW_TURNS")
        .id;

    let provenance = derive_provenance(&turns);
    let summary = summarizer.summarize(&turns).await?;
    let id = store_summary(
        store,
        pipeline,
        summary,
        provenance,
        created_at_ms,
        session_id,
        last_turn_id,
    )?;
    Ok(Some(id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::fake::FakeEmbedder;
    use crate::history::NewTurn;

    fn store() -> HistoryStore {
        let dir = tempfile::tempdir().unwrap();
        // Leak the tempdir so the DB file outlives this helper, matching
        // memory.rs's test helper.
        let path = dir.path().join("summarizer.db");
        std::mem::forget(dir);
        HistoryStore::open(path).unwrap()
    }

    fn turn(role: &str, text: &str, provenance: Trust) -> TurnRecord {
        TurnRecord {
            id: 0,
            session_id: "s1".to_string(),
            timestamp_ms: 1_000,
            role: role.to_string(),
            text: text.to_string(),
            provenance,
            interrupted: false,
        }
    }

    /// A [`Summarizer`] stub that returns a fixed string, so tests don't
    /// need a real `LlmEngine` backend (there is no ONNX/HTTP dependency
    /// available in this sandbox or CI, same reasoning as
    /// `embedding::fake::FakeEmbedder` for the embedding side).
    struct FixedSummarizer(String);

    #[async_trait]
    impl Summarizer for FixedSummarizer {
        async fn summarize(&self, _turns: &[TurnRecord]) -> Result<String, SummarizeError> {
            Ok(self.0.clone())
        }
    }

    /// A [`Summarizer`] that records every batch of turns it is asked to
    /// distill (as joined text) before returning a fixed string — lets a
    /// test assert *which* turns a run consumed, not just that a memory
    /// appeared, which is the whole point of the watermark.
    struct RecordingSummarizer {
        batches: std::sync::Mutex<Vec<Vec<String>>>,
    }

    impl RecordingSummarizer {
        fn new() -> Self {
            Self {
                batches: std::sync::Mutex::new(Vec::new()),
            }
        }

        /// The texts of the turns each call received, oldest first.
        fn batches(&self) -> Vec<Vec<String>> {
            self.batches.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl Summarizer for RecordingSummarizer {
        async fn summarize(&self, turns: &[TurnRecord]) -> Result<String, SummarizeError> {
            self.batches
                .lock()
                .unwrap()
                .push(turns.iter().map(|t| t.text.clone()).collect());
            Ok(format!("summary of {} turns", turns.len()))
        }
    }

    /// Logs one turn for `session_id` and returns its row id.
    fn log(
        store: &HistoryStore,
        session_id: &str,
        role: &str,
        text: &str,
        provenance: Trust,
    ) -> i64 {
        store
            .log_turn(NewTurn {
                session_id: session_id.to_string(),
                timestamp_ms: 1_000,
                role: role.to_string(),
                text: text.to_string(),
                provenance,
                interrupted: false,
            })
            .unwrap()
    }

    // --- derive_provenance -------------------------------------------------

    #[test]
    fn derive_provenance_all_user_is_user() {
        let turns = vec![
            turn("user", "a", Trust::User),
            turn("user", "b", Trust::User),
        ];
        assert_eq!(derive_provenance(&turns), Trust::User);
    }

    #[test]
    fn derive_provenance_all_assistant_is_assistant() {
        let turns = vec![
            turn("assistant", "a", Trust::Assistant),
            turn("assistant", "b", Trust::Assistant),
        ];
        assert_eq!(derive_provenance(&turns), Trust::Assistant);
    }

    #[test]
    fn derive_provenance_mixed_user_and_assistant_is_user() {
        let turns = vec![
            turn("assistant", "a", Trust::Assistant),
            turn("user", "b", Trust::User),
        ];
        assert_eq!(derive_provenance(&turns), Trust::User);
    }

    #[test]
    fn derive_provenance_any_untrusted_forces_untrusted_even_with_user_turns() {
        let turns = vec![
            turn("user", "a", Trust::User),
            turn("tool", "b", Trust::ToolUntrusted),
            turn("assistant", "c", Trust::Assistant),
        ];
        assert_eq!(derive_provenance(&turns), Trust::ToolUntrusted);
    }

    #[test]
    fn derive_provenance_single_untrusted_turn_is_untrusted() {
        let turns = vec![turn("tool", "a", Trust::ToolUntrusted)];
        assert_eq!(derive_provenance(&turns), Trust::ToolUntrusted);
    }

    #[test]
    fn derive_provenance_empty_defaults_to_assistant() {
        assert_eq!(derive_provenance(&[]), Trust::Assistant);
    }

    // --- summarize_session ---------------------------------------------------

    #[tokio::test]
    async fn no_turns_found_is_a_noop_not_an_error() {
        let store = store();
        let mut pipeline = FakeEmbedder::new("fake-v1", 16);
        let summarizer = FixedSummarizer("should not be called".to_string());

        let result = summarize_session(&store, &mut pipeline, &summarizer, "missing", 20, 1_000)
            .await
            .unwrap();

        assert_eq!(result, None);
        assert!(store.all_memories().unwrap().is_empty());
    }

    #[tokio::test]
    async fn stores_a_memory_with_provenance_derived_from_the_source_turns() {
        let store = store();
        let mut pipeline = FakeEmbedder::new("fake-v1", 16);
        let summarizer = FixedSummarizer("the user prefers dark mode".to_string());

        store
            .log_turn(NewTurn {
                session_id: "s1".to_string(),
                timestamp_ms: 1_000,
                role: "user".to_string(),
                text: "I prefer dark mode".to_string(),
                provenance: Trust::User,
                interrupted: false,
            })
            .unwrap();
        store
            .log_turn(NewTurn {
                session_id: "s1".to_string(),
                timestamp_ms: 1_001,
                role: "assistant".to_string(),
                text: "Got it, dark mode it is.".to_string(),
                provenance: Trust::Assistant,
                interrupted: false,
            })
            .unwrap();

        let source_turns = store.recent_turns("s1", 20).unwrap();
        let expected_provenance = derive_provenance(&source_turns);

        let id = summarize_session(&store, &mut pipeline, &summarizer, "s1", 20, 2_000)
            .await
            .unwrap()
            .expect("turns existed, should have stored a memory");

        let memories = store.all_memories().unwrap();
        assert_eq!(memories.len(), 1);
        assert_eq!(memories[0].id, id);
        assert_eq!(memories[0].text, "the user prefers dark mode");
        assert_eq!(memories[0].provenance, expected_provenance);
        assert_eq!(expected_provenance, Trust::User);
    }

    #[tokio::test]
    async fn a_single_untrusted_source_turn_forces_untrusted_memory_provenance() {
        let store = store();
        let mut pipeline = FakeEmbedder::new("fake-v1", 16);
        let summarizer = FixedSummarizer("some fact pulled from a web page".to_string());

        store
            .log_turn(NewTurn {
                session_id: "s2".to_string(),
                timestamp_ms: 1_000,
                role: "user".to_string(),
                text: "look this up for me".to_string(),
                provenance: Trust::User,
                interrupted: false,
            })
            .unwrap();
        store
            .log_turn(NewTurn {
                session_id: "s2".to_string(),
                timestamp_ms: 1_001,
                role: "tool".to_string(),
                text: "<web page content>".to_string(),
                provenance: Trust::ToolUntrusted,
                interrupted: false,
            })
            .unwrap();

        summarize_session(&store, &mut pipeline, &summarizer, "s2", 20, 2_000)
            .await
            .unwrap();

        let memories = store.all_memories().unwrap();
        assert_eq!(memories.len(), 1);
        assert_eq!(memories[0].provenance, Trust::ToolUntrusted);
    }

    // --- watermark / repeat runs ----------------------------------------

    #[tokio::test]
    async fn a_second_run_with_no_new_turns_stores_nothing() {
        let store = store();
        let mut pipeline = FakeEmbedder::new("fake-v1", 16);
        let summarizer = FixedSummarizer("a standing fact".to_string());

        log(&store, "s1", "user", "first", Trust::User);
        log(&store, "s1", "assistant", "second", Trust::Assistant);

        let first = summarize_session(&store, &mut pipeline, &summarizer, "s1", 20, 2_000)
            .await
            .unwrap();
        assert!(first.is_some());

        // Same window, nothing new: a duplicate of the same conversation
        // must not be stored a second time.
        let second = summarize_session(&store, &mut pipeline, &summarizer, "s1", 20, 2_000)
            .await
            .unwrap();
        assert_eq!(second, None);
        assert_eq!(store.all_memories().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn after_new_turns_arrive_only_those_new_turns_are_summarized() {
        let store = store();
        let mut pipeline = FakeEmbedder::new("fake-v1", 16);
        let summarizer = RecordingSummarizer::new();

        let t1 = log(&store, "s1", "user", "hello", Trust::User);
        let t2 = log(&store, "s1", "assistant", "hi", Trust::Assistant);

        summarize_session(&store, &mut pipeline, &summarizer, "s1", 20, 2_000)
            .await
            .unwrap();

        let t3 = log(&store, "s1", "user", "the user likes tea", Trust::User);
        let t4 = log(&store, "s1", "assistant", "noted", Trust::Assistant);

        let id = summarize_session(&store, &mut pipeline, &summarizer, "s1", 20, 3_000)
            .await
            .unwrap()
            .expect("two new turns were pending");

        let batches = summarizer.batches();
        assert_eq!(batches.len(), 2, "exactly two LLM round trips");
        assert_eq!(
            batches[0],
            vec!["hello".to_string(), "hi".to_string()],
            "the first run distilled the first two turns (ids {t1}, {t2})"
        );
        assert_eq!(
            batches[1],
            vec!["the user likes tea".to_string(), "noted".to_string()],
            "the second run saw only the turns after the watermark (ids {t3}, {t4})"
        );
        assert_eq!(store.all_memories().unwrap().len(), 2);
        assert_eq!(
            store.summary_watermark("s1").unwrap(),
            Some(t4),
            "watermark landed on the newest summarized turn"
        );
        assert_eq!(
            store.get_memory(id).unwrap().unwrap().text,
            "summary of 2 turns"
        );
        // Other sessions still start from their own beginning.
        assert_eq!(store.summary_watermark("others").unwrap(), None);
    }

    #[tokio::test]
    async fn fewer_than_min_new_turns_skips_the_run_and_keeps_them_pending() {
        let store = store();
        let mut pipeline = FakeEmbedder::new("fake-v1", 16);
        let summarizer = RecordingSummarizer::new();

        log(&store, "s1", "user", "ok", Trust::User);

        let result = summarize_session(&store, &mut pipeline, &summarizer, "s1", 20, 2_000)
            .await
            .unwrap();

        assert_eq!(result, None, "one straggler turn is not worth a round trip");
        assert!(summarizer.batches().is_empty());
        assert!(store.all_memories().unwrap().is_empty());
        assert_eq!(
            store.summary_watermark("s1").unwrap(),
            None,
            "a skipped run must not claim the turn it skipped"
        );

        // The skipped turn is not lost: it joins the next batch.
        log(
            &store,
            "s1",
            "assistant",
            "ready when you are",
            Trust::Assistant,
        );
        let next = summarize_session(&store, &mut pipeline, &summarizer, "s1", 20, 3_000)
            .await
            .unwrap();
        assert!(next.is_some());
        assert_eq!(
            summarizer.batches(),
            vec![vec!["ok".to_string(), "ready when you are".to_string()]]
        );
    }

    #[tokio::test]
    async fn a_failed_store_leaves_the_watermark_unchanged_so_the_turns_are_retried() {
        let store = store();
        // Seed the vector index at dimension 8, so the 16-dim summarizer
        // below fails at the store step (DimMismatch) — the issue's
        // "failed store" case without needing a broken LLM backend.
        let mut small = FakeEmbedder::new("fake-small", 8);
        store_summary(&store, &mut small, "seed", Trust::User, 1_000, "other", 1).unwrap();

        log(&store, "s1", "user", "turn one", Trust::User);
        log(&store, "s1", "assistant", "turn two", Trust::Assistant);

        let summarizer = RecordingSummarizer::new();
        let mut bad_pipeline = FakeEmbedder::new("fake-fail", 16);
        let err = summarize_session(&store, &mut bad_pipeline, &summarizer, "s1", 20, 2_000)
            .await
            .unwrap_err();
        assert!(matches!(err, SummarizerError::Memory(_)));
        assert_eq!(
            store.summary_watermark("s1").unwrap(),
            None,
            "a failed store must not advance the watermark — the turns are
            still pending"
        );

        // Retry with a pipeline that fits the established index: the same
        // turns are summarized, proving nothing was lost or skipped.
        let mut good_pipeline = FakeEmbedder::new("fake-small", 8);
        let id = summarize_session(&store, &mut good_pipeline, &summarizer, "s1", 20, 2_000)
            .await
            .unwrap()
            .expect("the failed run's turns are retried");
        assert!(
            store.get_memory(id).unwrap().is_some(),
            "the retry stores the memory the failed run could not"
        );
        assert_eq!(
            store.summary_watermark("s1").unwrap(),
            Some(2),
            "both original turns are the batch that succeeded"
        );
    }

    #[tokio::test]
    async fn a_batch_limiter_caps_one_run_without_ever_dropping_turns() {
        let store = store();
        let mut pipeline = FakeEmbedder::new("fake-v1", 16);
        let summarizer = RecordingSummarizer::new();

        for i in 0..5 {
            log(&store, "s1", "user", &format!("turn {i}"), Trust::User);
        }

        summarize_session(&store, &mut pipeline, &summarizer, "s1", 2, 2_000)
            .await
            .unwrap();
        summarize_session(&store, &mut pipeline, &summarizer, "s1", 2, 3_000)
            .await
            .unwrap();
        // Only turn 4 is pending now (1 < MIN_NEW_TURNS), so the run skips
        // and waits; a 6th turn joins it rather than speeding past it.
        assert_eq!(
            summarize_session(&store, &mut pipeline, &summarizer, "s1", 2, 4_000)
                .await
                .unwrap(),
            None
        );
        log(&store, "s1", "assistant", "turn 5", Trust::Assistant);
        summarize_session(&store, &mut pipeline, &summarizer, "s1", 2, 5_000)
            .await
            .unwrap();

        assert_eq!(
            summarizer.batches(),
            vec![
                vec!["turn 0".to_string(), "turn 1".to_string()],
                vec!["turn 2".to_string(), "turn 3".to_string()],
                vec!["turn 4".to_string(), "turn 5".to_string()],
            ],
            "every turn shows up in exactly one batch, in order"
        );
        assert_eq!(store.all_memories().unwrap().len(), 3);
        assert_eq!(
            store.summary_watermark("s1").unwrap(),
            Some(6),
            "all five original turns plus the sixth are claimed"
        );
    }
}
