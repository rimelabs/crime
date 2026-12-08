//! Bounded worker thread pool for running CPU-intensive audio processing off
//! async executor threads.

use std::any::Any;
use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::num::NonZeroUsize;
use std::panic::{self, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};

use futures::FutureExt;
use futures::stream::Stream;

use crate::{AudioFormat, commit_inline};

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Bounded worker thread pool for offloading CPU-intensive [`AudioStream`]
/// processing (WSOLA time scaling, FFT resampling, and lossy codecs) off async
/// executor threads.
///
/// Cloning an `Executor` is cheap and shares the same underlying worker pool.
/// Idle streams hold neither a worker thread nor a queue slot while waiting on
/// upstream audio samples. Each active stream dispatches bounded turns of input
/// samples so concurrent streams share the pool fairly and cancellation takes
/// effect between turns.
///
/// Dropping the last `Executor` handle and all streams using it closes the
/// queue and joins the worker threads once any in-flight turns finish.
///
/// [`AudioStream`]: crate::AudioStream
///
/// # Example
///
/// ```
/// # fn main() -> std::io::Result<()> {
/// use std::num::NonZeroUsize;
/// use crime::Executor;
///
/// let executor = Executor::try_new(NonZeroUsize::new(2).unwrap())?;
/// assert_eq!(executor.num_threads().get(), 2);
/// # #[cfg(feature = "mp3")]
/// # {
/// use crime::{AudioFormat, AudioStream, Mp3BitRate, Mp3Quality};
/// use futures::{StreamExt, executor::block_on, stream};
///
/// let samples = stream::iter(vec![0.0f32; 4_800]);
/// let chunks = block_on(async {
///     AudioStream::new(24_000, samples)
///         .with_executor(executor)
///         .commit(
///             24_000,
///             1.0,
///             AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
///         )
///         .await
///         .collect::<Vec<_>>()
///         .await
/// });
/// assert!(!chunks.is_empty());
/// # }
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Executor {
    pool: Arc<Pool>,
}

impl Executor {
    /// Creates a new executor backed by `num_threads` named worker threads.
    ///
    /// Returns an [`io::Error`] if spawning any worker thread fails; any
    /// threads already started before the failure are shut down and joined
    /// before returning.
    pub fn try_new(num_threads: NonZeroUsize) -> io::Result<Self> {
        let queue = Arc::new(SharedQueue {
            state: Mutex::new(QueueState {
                jobs: VecDeque::new(),
                closed: false,
            }),
            available: Condvar::new(),
        });

        let mut pool = Pool {
            queue: Arc::clone(&queue),
            workers: Vec::with_capacity(num_threads.get()),
            num_threads,
        };

        for index in 0..num_threads.get() {
            let worker_queue = Arc::clone(&queue);
            let handle = thread::Builder::new()
                .name(format!("crime-worker-{index}"))
                .spawn(move || worker_loop(worker_queue))?;
            pool.workers.push(handle);
        }

        Ok(Self {
            pool: Arc::new(pool),
        })
    }

    /// Returns the number of worker threads owned by this executor.
    pub fn num_threads(&self) -> NonZeroUsize {
        self.pool.num_threads
    }

    fn submit(&self, job: Job) {
        let mut state = self
            .pool
            .queue
            .state
            .lock()
            .expect("crime executor queue lock poisoned");
        debug_assert!(!state.closed, "cannot submit job to a closed executor");
        state.jobs.push_back(job);
        self.pool.queue.available.notify_one();
    }
}

impl fmt::Debug for Executor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Executor")
            .field("num_threads", &self.pool.num_threads)
            .finish()
    }
}

struct QueueState {
    jobs: VecDeque<Job>,
    closed: bool,
}

struct SharedQueue {
    state: Mutex<QueueState>,
    available: Condvar,
}

struct Pool {
    queue: Arc<SharedQueue>,
    workers: Vec<JoinHandle<()>>,
    num_threads: NonZeroUsize,
}

impl Drop for Pool {
    fn drop(&mut self) {
        let abandoned = {
            let mut state = self
                .queue
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.closed = true;
            // All Executor handles and OffloadedStreams referencing this Pool
            // have already been dropped, so any remaining queued jobs belong
            // to cancelled streams.
            let abandoned = std::mem::take(&mut state.jobs);
            self.queue.available.notify_all();
            abandoned
        };
        drop(abandoned);

        let current_id = thread::current().id();
        for handle in self.workers.drain(..) {
            if handle.thread().id() != current_id {
                let _ = handle.join();
            }
        }
    }
}

fn worker_loop(queue: Arc<SharedQueue>) {
    loop {
        let job = {
            let mut state = match queue.state.lock() {
                Ok(guard) => guard,
                Err(_) => return,
            };
            loop {
                if state.closed {
                    return;
                }
                if let Some(job) = state.jobs.pop_front() {
                    break job;
                }
                state = match queue.available.wait(state) {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
            }
        };
        job();
    }
}

/// Bounds input samples processed per worker turn to ~200 ms of output audio so
/// bursts stream incrementally, share workers fairly, and cancel promptly even
/// when time scaling slows the audio down.
fn max_turn_samples(input_sample_rate: u32, time_scale_factor: f32) -> usize {
    let base = (input_sample_rate as usize / 5).max(1);
    if time_scale_factor.is_finite() && time_scale_factor > 1.0 {
        ((base as f32) / time_scale_factor).floor().max(1.0) as usize
    } else {
        base
    }
}

/// Synchronous feed bridged between a worker turn and the internal audio stream.
struct SampleFeed {
    pending: Option<Vec<f32>>,
    eof: bool,
}

/// Synchronous `Stream<Item = f32>` that drains one turn's sample batch.
struct SampleFeedStream {
    feed: Arc<Mutex<SampleFeed>>,
    current: std::vec::IntoIter<f32>,
}

impl Stream for SampleFeedStream {
    type Item = f32;

    fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(sample) = this.current.next() {
                return Poll::Ready(Some(sample));
            }
            let mut feed = this.feed.lock().expect("crime sample feed lock poisoned");
            if let Some(next_chunk) = feed.pending.take() {
                drop(feed);
                this.current = next_chunk.into_iter();
                continue;
            }
            return if feed.eof {
                Poll::Ready(None)
            } else {
                Poll::Pending
            };
        }
    }
}

struct PipelineConfig {
    input_sample_rate: u32,
    output_sample_rate: u32,
    time_scale_factor: f32,
    format: AudioFormat,
}

struct Pipeline {
    feed: Arc<Mutex<SampleFeed>>,
    stream: Pin<Box<dyn Stream<Item = Vec<u8>> + Send + 'static>>,
}

impl Pipeline {
    fn new(config: PipelineConfig) -> Self {
        let feed = Arc::new(Mutex::new(SampleFeed {
            pending: None,
            eof: false,
        }));
        let sample_stream = SampleFeedStream {
            feed: Arc::clone(&feed),
            current: Vec::new().into_iter(),
        };
        let stream = commit_inline(
            Box::pin(sample_stream),
            config.input_sample_rate,
            config.output_sample_rate,
            config.time_scale_factor,
            config.format,
        )
        .now_or_never()
        .expect("internal audio stream initialization never suspends");

        Self { feed, stream }
    }

    /// Feeds `samples` and optional `eof`, polling the internal pipeline until
    /// all queued samples are consumed or the stream finishes.
    fn step(&mut self, samples: Vec<f32>, eof: bool) -> (Vec<Vec<u8>>, bool) {
        {
            let mut feed = self.feed.lock().expect("crime sample feed lock poisoned");
            debug_assert!(
                feed.pending.is_none(),
                "previous turn must drain pending samples"
            );
            if !samples.is_empty() {
                feed.pending = Some(samples);
            }
            if eof {
                feed.eof = true;
            }
        }

        let mut cx = Context::from_waker(Waker::noop());
        let mut chunks = Vec::new();
        loop {
            match self.stream.as_mut().poll_next(&mut cx) {
                Poll::Ready(Some(bytes)) => chunks.push(bytes),
                Poll::Ready(None) => return (chunks, true),
                Poll::Pending => {
                    assert!(
                        !eof,
                        "internal audio stream stalled while flushing at end of input"
                    );
                    return (chunks, false);
                }
            }
        }
    }
}

enum PipelineState {
    Uninitialized(PipelineConfig),
    Active(Pipeline),
}

impl PipelineState {
    fn run_turn(self, samples: Vec<f32>, eof: bool) -> (Option<PipelineState>, Vec<Vec<u8>>, bool) {
        let mut pipeline = match self {
            PipelineState::Uninitialized(config) => Pipeline::new(config),
            PipelineState::Active(pipeline) => pipeline,
        };
        let (chunks, done) = pipeline.step(samples, eof);
        let next_state = if done {
            None
        } else {
            Some(PipelineState::Active(pipeline))
        };
        (next_state, chunks, done)
    }
}

enum TurnOutcome {
    Ready {
        pipeline: Option<PipelineState>,
        chunks: Vec<Vec<u8>>,
        done: bool,
    },
    Panicked(Box<dyn Any + Send + 'static>),
}

/// Shared handoff slot for one in-flight worker turn.
struct TurnSlot {
    waker: Option<Waker>,
    cancelled: bool,
    outcome: Option<TurnOutcome>,
}

enum StreamState {
    Idle(PipelineState),
    InFlight(Arc<Mutex<TurnSlot>>),
    Done,
}

struct OffloadedStream<'a> {
    executor: Executor,
    input: Pin<Box<dyn Stream<Item = f32> + Send + 'a>>,
    input_done: bool,
    buffered_chunks: VecDeque<Vec<u8>>,
    max_turn_samples: usize,
    state: StreamState,
}

impl Drop for OffloadedStream<'_> {
    fn drop(&mut self) {
        if let StreamState::InFlight(slot) = &self.state {
            let (dropped_waker, dropped_outcome) = {
                let mut guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                guard.cancelled = true;
                (guard.waker.take(), guard.outcome.take())
            };
            drop(dropped_waker);
            drop(dropped_outcome);
        }
    }
}

impl Stream for OffloadedStream<'_> {
    type Item = Vec<u8>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();

        loop {
            if let Some(chunk) = this.buffered_chunks.pop_front() {
                return Poll::Ready(Some(chunk));
            }

            match std::mem::replace(&mut this.state, StreamState::Done) {
                StreamState::Done => return Poll::Ready(None),
                StreamState::InFlight(slot) => {
                    let (outcome, old_waker) = {
                        let mut guard = slot.lock().expect("crime turn slot lock poisoned");
                        match guard.outcome.take() {
                            Some(outcome) => (Some(outcome), guard.waker.take()),
                            None => {
                                let replaced = match &guard.waker {
                                    Some(existing) if existing.will_wake(cx.waker()) => None,
                                    _ => guard.waker.replace(cx.waker().clone()),
                                };
                                (None, replaced)
                            }
                        }
                    };
                    drop(old_waker);

                    match outcome {
                        None => {
                            this.state = StreamState::InFlight(slot);
                            return Poll::Pending;
                        }
                        Some(TurnOutcome::Panicked(payload)) => {
                            this.state = StreamState::Done;
                            panic::resume_unwind(payload);
                        }
                        Some(TurnOutcome::Ready {
                            pipeline,
                            chunks,
                            done,
                        }) => {
                            this.buffered_chunks.extend(chunks);
                            this.state = if done {
                                StreamState::Done
                            } else {
                                StreamState::Idle(
                                    pipeline.expect("non-done worker turn must return pipeline"),
                                )
                            };
                        }
                    }
                }
                StreamState::Idle(pipeline) => {
                    if this.input_done {
                        this.state = StreamState::Done;
                        return Poll::Ready(None);
                    }

                    let (lower, _) = this.input.size_hint();
                    let mut batch = Vec::with_capacity(lower.min(this.max_turn_samples));
                    let mut eof = false;

                    while batch.len() < this.max_turn_samples {
                        match this.input.as_mut().poll_next(cx) {
                            Poll::Ready(Some(sample)) => batch.push(sample),
                            Poll::Ready(None) => {
                                eof = true;
                                this.input_done = true;
                                break;
                            }
                            Poll::Pending => break,
                        }
                    }

                    if batch.is_empty() && !eof {
                        this.state = StreamState::Idle(pipeline);
                        return Poll::Pending;
                    }

                    let slot = Arc::new(Mutex::new(TurnSlot {
                        waker: Some(cx.waker().clone()),
                        cancelled: false,
                        outcome: None,
                    }));
                    let worker_slot = Arc::clone(&slot);
                    this.executor.submit(Box::new(move || {
                        {
                            let guard = worker_slot
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            if guard.cancelled {
                                return;
                            }
                        }

                        // Catch panics (such as invalid codec parameters) so the
                        // worker thread remains healthy and the caller receives
                        // the panic on its next poll rather than hanging.
                        let outcome = match panic::catch_unwind(AssertUnwindSafe(move || {
                            pipeline.run_turn(batch, eof)
                        })) {
                            Ok((pipeline, chunks, done)) => TurnOutcome::Ready {
                                pipeline,
                                chunks,
                                done,
                            },
                            Err(payload) => TurnOutcome::Panicked(payload),
                        };

                        let (waker, discarded) = {
                            let mut guard = worker_slot
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            if guard.cancelled {
                                (None, Some(outcome))
                            } else {
                                guard.outcome = Some(outcome);
                                (guard.waker.take(), None)
                            }
                        };
                        drop(discarded);
                        if let Some(waker) = waker {
                            waker.wake();
                        }
                    }));
                    this.state = StreamState::InFlight(slot);

                    return Poll::Pending;
                }
            }
        }
    }
}

pub(crate) fn offload<'a>(
    executor: Executor,
    input: Pin<Box<dyn Stream<Item = f32> + Send + 'a>>,
    input_sample_rate: u32,
    output_sample_rate: u32,
    time_scale_factor: f32,
    format: AudioFormat,
) -> Pin<Box<dyn Stream<Item = Vec<u8>> + Send + 'a>> {
    Box::pin(OffloadedStream {
        executor,
        input,
        input_done: false,
        buffered_chunks: VecDeque::new(),
        max_turn_samples: max_turn_samples(input_sample_rate, time_scale_factor),
        state: StreamState::Idle(PipelineState::Uninitialized(PipelineConfig {
            input_sample_rate,
            output_sample_rate,
            time_scale_factor,
            format,
        })),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One-shot condition gate that automatically opens on drop so blocked
    /// worker threads cannot deadlock `Pool::drop` if a test assertion panics.
    #[cfg(any(feature = "mp3", all(feature = "pcm", feature = "wav")))]
    struct Gate {
        open: Mutex<bool>,
        notify: Condvar,
    }

    #[cfg(any(feature = "mp3", all(feature = "pcm", feature = "wav")))]
    impl Gate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                open: Mutex::new(false),
                notify: Condvar::new(),
            })
        }

        fn open(&self) {
            let mut open = self.open.lock().unwrap();
            *open = true;
            self.notify.notify_all();
        }

        fn wait(&self) {
            let mut open = self.open.lock().unwrap();
            while !*open {
                open = self.notify.wait(open).unwrap();
            }
        }
    }

    #[cfg(any(feature = "mp3", all(feature = "pcm", feature = "wav")))]
    struct ReleaseOnDrop(Arc<Gate>);

    #[cfg(any(feature = "mp3", all(feature = "pcm", feature = "wav")))]
    impl ReleaseOnDrop {
        fn release(&self) {
            self.0.open();
        }
    }

    #[cfg(any(feature = "mp3", all(feature = "pcm", feature = "wav")))]
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.0.open();
        }
    }

    #[test]
    fn executor_is_send_sync_clone_debug() {
        fn assert_traits<T: Send + Sync + Clone + fmt::Debug + 'static>() {}
        assert_traits::<Executor>();

        let count = NonZeroUsize::new(3).unwrap();
        let executor = Executor::try_new(count).unwrap();
        assert_eq!(executor.num_threads(), count);
        assert!(format!("{executor:?}").contains("3"));
    }

    #[test]
    fn max_turn_samples_scales_with_rate_and_time_scale() {
        assert_eq!(max_turn_samples(24_000, 1.0), 4_800);
        assert_eq!(max_turn_samples(16_000, 1.0), 3_200);
        assert_eq!(max_turn_samples(48_000, 1.0), 9_600);
        assert_eq!(max_turn_samples(24_000, 2.0), 2_400);
        assert_eq!(max_turn_samples(24_000, 10.0), 480);
        assert_eq!(max_turn_samples(24_000, 0.5), 4_800);
        assert_eq!(max_turn_samples(24_000, f32::INFINITY), 4_800);
        assert_eq!(max_turn_samples(0, 1.0), 1);
        assert_eq!(max_turn_samples(4, 1.0), 1);
    }

    #[cfg(feature = "mp3")]
    #[test]
    fn offloaded_poll_returns_pending_and_wakes_from_worker_thread() {
        use crate::{AudioStream, Mp3BitRate, Mp3Quality};
        use futures::{StreamExt, executor::block_on, stream};
        use std::task::Wake;
        use std::thread::ThreadId;

        struct RecordingWaker {
            woken: Mutex<Option<(ThreadId, Option<String>)>>,
            notify: Condvar,
        }

        impl Wake for RecordingWaker {
            fn wake(self: Arc<Self>) {
                self.wake_by_ref();
            }

            fn wake_by_ref(self: &Arc<Self>) {
                let current = thread::current();
                let mut guard = self.woken.lock().unwrap();
                *guard = Some((current.id(), current.name().map(str::to_owned)));
                self.notify.notify_all();
            }
        }

        let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
        let samples: Vec<f32> = (0..12_000).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();

        let mut out = block_on(
            AudioStream::new(24_000, stream::iter(samples))
                .with_executor(executor)
                .commit(
                    24_000,
                    1.0,
                    AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
                ),
        );

        let recorder = Arc::new(RecordingWaker {
            woken: Mutex::new(None),
            notify: Condvar::new(),
        });
        let waker = Waker::from(Arc::clone(&recorder));
        let mut cx = Context::from_waker(&waker);

        // First poll dispatches the DSP turn to the worker pool and must not block inline.
        assert!(matches!(out.as_mut().poll_next(&mut cx), Poll::Pending));

        let (worker_id, worker_name) = {
            let mut guard = recorder.woken.lock().unwrap();
            while guard.is_none() {
                guard = recorder.notify.wait(guard).unwrap();
            }
            guard.take().unwrap()
        };

        assert_ne!(worker_id, thread::current().id());
        assert!(
            worker_name
                .as_deref()
                .is_some_and(|name| name.starts_with("crime-worker-")),
            "expected wake from named crime worker thread, got {worker_name:?}"
        );

        let remaining: Vec<Vec<u8>> = block_on(out.collect());
        assert!(remaining.iter().map(Vec::len).sum::<usize>() > 0);
    }

    #[cfg(feature = "pcm")]
    #[test]
    fn resampled_or_time_scaled_pcm_offloads_to_worker_thread() {
        use crate::{AudioStream, LinearPcmEncoding, PcmEncoding};
        use futures::{StreamExt, executor::block_on, stream};
        use std::task::Wake;
        use std::thread::ThreadId;

        struct RecordingWaker {
            woken: Mutex<Option<ThreadId>>,
            notify: Condvar,
        }

        impl Wake for RecordingWaker {
            fn wake(self: Arc<Self>) {
                self.wake_by_ref();
            }

            fn wake_by_ref(self: &Arc<Self>) {
                let mut guard = self.woken.lock().unwrap();
                *guard = Some(thread::current().id());
                self.notify.notify_all();
            }
        }

        let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
        let samples: Vec<f32> = (0..9_600).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();

        for (output_rate, time_scale) in [(16_000, 1.0f32), (24_000, 0.8)] {
            let mut out = block_on(
                AudioStream::new(24_000, stream::iter(samples.clone()))
                    .with_executor(executor.clone())
                    .commit(
                        output_rate,
                        time_scale,
                        AudioFormat::Pcm(PcmEncoding::LinearPcm(LinearPcmEncoding::Int16)),
                    ),
            );
            let recorder = Arc::new(RecordingWaker {
                woken: Mutex::new(None),
                notify: Condvar::new(),
            });
            let waker = Waker::from(Arc::clone(&recorder));
            let mut cx = Context::from_waker(&waker);
            assert!(matches!(out.as_mut().poll_next(&mut cx), Poll::Pending));

            let worker_id = {
                let mut guard = recorder.woken.lock().unwrap();
                while guard.is_none() {
                    guard = recorder.notify.wait(guard).unwrap();
                }
                guard.take().unwrap()
            };
            assert_ne!(worker_id, thread::current().id());
            let bytes: Vec<u8> = block_on(out.collect::<Vec<_>>())
                .into_iter()
                .flatten()
                .collect();
            assert!(!bytes.is_empty());
        }
    }

    #[cfg(all(feature = "pcm", feature = "wav"))]
    #[test]
    fn plain_pcm_and_wav_bypass_blocked_executor() {
        use crate::{AudioStream, LinearPcmEncoding, PcmEncoding};
        use futures::{StreamExt, executor::block_on, stream};

        let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
        let started = Gate::new();
        let release = ReleaseOnDrop(Gate::new());

        let started_worker = Arc::clone(&started);
        let release_worker = Arc::clone(&release.0);
        executor.submit(Box::new(move || {
            started_worker.open();
            release_worker.wait();
        }));
        started.wait();

        // The single worker thread is now blocked. Plain PCM and WAV at the same
        // sample rate and 1.0x speed must still complete immediately inline.
        let samples: Vec<f32> = (0..1_024).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        for format in [
            AudioFormat::Pcm(PcmEncoding::LinearPcm(LinearPcmEncoding::Int16)),
            AudioFormat::Pcm(PcmEncoding::LinearPcm(LinearPcmEncoding::Float16)),
            AudioFormat::Pcm(PcmEncoding::LinearPcm(LinearPcmEncoding::Float32)),
            AudioFormat::Pcm(PcmEncoding::G711MuLaw),
            AudioFormat::Wav(LinearPcmEncoding::Int16),
        ] {
            let bytes: Vec<u8> = block_on(async {
                AudioStream::new(24_000, stream::iter(samples.clone()))
                    .with_executor(executor.clone())
                    .commit(24_000, 1.0, format)
                    .await
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .flatten()
                    .collect()
            });
            assert!(!bytes.is_empty());
        }

        release.release();
    }

    #[cfg(feature = "mp3")]
    #[test]
    fn dropping_stream_while_turn_is_queued_cancels_cleanly() {
        use crate::{AudioStream, Mp3BitRate, Mp3Quality};
        use futures::{StreamExt, executor::block_on, stream};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
        let started = Gate::new();
        let release = ReleaseOnDrop(Gate::new());

        let started_worker = Arc::clone(&started);
        let release_worker = Arc::clone(&release.0);
        executor.submit(Box::new(move || {
            started_worker.open();
            release_worker.wait();
        }));
        started.wait();

        // Queue a single bounded turn behind the blocked worker, then drop the
        // stream before the worker can pick it up.
        let samples: Vec<f32> = (0..24_000).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();
        let pulled = AtomicUsize::new(0);
        let mut cancelled_stream = block_on(
            AudioStream::new(
                24_000,
                stream::iter(samples.iter().copied()).inspect(|_| {
                    pulled.fetch_add(1, Ordering::Relaxed);
                }),
            )
            .with_executor(executor.clone())
            .commit(
                24_000,
                1.0,
                AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
            ),
        );
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(
            cancelled_stream.as_mut().poll_next(&mut cx),
            Poll::Pending
        ));
        assert_eq!(
            pulled.load(Ordering::Relaxed),
            max_turn_samples(24_000, 1.0)
        );
        drop(cancelled_stream);

        let ran_sentinel = Arc::new(AtomicBool::new(false));
        let ran_sentinel_worker = Arc::clone(&ran_sentinel);
        executor.submit(Box::new(move || {
            ran_sentinel_worker.store(true, Ordering::Release);
        }));

        release.release();

        // Follow-up stream on the same 1-thread executor must succeed cleanly.
        let chunks = block_on(async {
            AudioStream::new(24_000, stream::iter(samples))
                .with_executor(executor)
                .commit(
                    24_000,
                    1.0,
                    AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
                )
                .await
                .collect::<Vec<_>>()
                .await
        });
        assert!(ran_sentinel.load(Ordering::Acquire));
        assert_eq!(
            pulled.load(Ordering::Relaxed),
            max_turn_samples(24_000, 1.0)
        );
        assert!(chunks.iter().map(Vec::len).sum::<usize>() > 0);
    }

    #[cfg(feature = "mp3")]
    #[test]
    fn repolling_in_flight_stream_replaces_waker() {
        use crate::{AudioStream, Mp3BitRate, Mp3Quality};
        use futures::{StreamExt, executor::block_on, stream};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::Wake;

        struct CountingWaker {
            count: AtomicUsize,
            woken: Gate,
        }

        impl Wake for CountingWaker {
            fn wake(self: Arc<Self>) {
                self.wake_by_ref();
            }

            fn wake_by_ref(self: &Arc<Self>) {
                self.count.fetch_add(1, Ordering::Relaxed);
                self.woken.open();
            }
        }

        let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
        let started = Gate::new();
        let release = ReleaseOnDrop(Gate::new());

        let started_worker = Arc::clone(&started);
        let release_worker = Arc::clone(&release.0);
        executor.submit(Box::new(move || {
            started_worker.open();
            release_worker.wait();
        }));
        started.wait();

        let samples: Vec<f32> = (0..4_800).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();
        let mut out = block_on(
            AudioStream::new(24_000, stream::iter(samples))
                .with_executor(executor)
                .commit(
                    24_000,
                    1.0,
                    AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
                ),
        );

        let first = Arc::new(CountingWaker {
            count: AtomicUsize::new(0),
            woken: Gate {
                open: Mutex::new(false),
                notify: Condvar::new(),
            },
        });
        let second = Arc::new(CountingWaker {
            count: AtomicUsize::new(0),
            woken: Gate {
                open: Mutex::new(false),
                notify: Condvar::new(),
            },
        });

        let first_waker = Waker::from(Arc::clone(&first));
        assert!(matches!(
            out.as_mut()
                .poll_next(&mut Context::from_waker(&first_waker)),
            Poll::Pending
        ));

        // Re-poll with a different waker while the turn is still queued.
        let second_waker = Waker::from(Arc::clone(&second));
        assert!(matches!(
            out.as_mut()
                .poll_next(&mut Context::from_waker(&second_waker)),
            Poll::Pending
        ));

        release.release();
        second.woken.wait();

        assert_eq!(first.count.load(Ordering::Relaxed), 0);
        assert_eq!(second.count.load(Ordering::Relaxed), 1);

        let bytes: Vec<u8> = block_on(out.collect::<Vec<_>>())
            .into_iter()
            .flatten()
            .collect();
        assert!(!bytes.is_empty());
    }

    #[cfg(feature = "mp3")]
    #[test]
    fn worker_panic_propagates_without_killing_pool() {
        use crate::{AudioStream, Mp3BitRate, Mp3Quality};
        use futures::{StreamExt, executor::block_on, stream};

        let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
        let samples: Vec<f32> = (0..4_800).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();

        // Invalid output sample rate (0) and invalid time scale factors (-1.0, 0.0,
        // inf, huge slowdown with analysis_hop == 0) must propagate panics cleanly
        // without hanging or killing the single worker thread.
        for (output_rate, time_scale) in [
            (0, 1.0f32),
            (24_000, -1.0),
            (24_000, 0.0),
            (24_000, f32::INFINITY),
            (24_000, 400.0),
        ] {
            let panic_result = panic::catch_unwind(AssertUnwindSafe(|| {
                block_on(async {
                    AudioStream::new(24_000, stream::iter(samples.clone()))
                        .with_executor(executor.clone())
                        .commit(
                            output_rate,
                            time_scale,
                            AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
                        )
                        .await
                        .collect::<Vec<_>>()
                        .await
                })
            }));
            assert!(
                panic_result.is_err(),
                "expected panic for output_rate={output_rate}, time_scale={time_scale}"
            );
        }

        // The single worker thread must still be alive and able to process valid work.
        let output: Vec<u8> = block_on(async {
            AudioStream::new(24_000, stream::iter(samples))
                .with_executor(executor)
                .commit(
                    24_000,
                    1.0,
                    AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
                )
                .await
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .flatten()
                .collect()
        });
        assert!(!output.is_empty());
    }

    #[cfg(feature = "mp3")]
    #[test]
    fn dropping_stream_mid_flight_recovers_and_cleans_up() {
        use crate::{AudioStream, Mp3BitRate, Mp3Quality};
        use futures::{StreamExt, executor::block_on, stream};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
        let samples: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();

        let mut stream = block_on(
            AudioStream::new(24_000, stream::iter(samples))
                .with_executor(executor.clone())
                .commit(
                    24_000,
                    0.8,
                    AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
                ),
        );

        // Complete Turn 1, then drain its buffered output chunks until Turn 2 is
        // genuinely dispatched (InFlight) and returns Poll::Pending, then drop.
        assert!(block_on(stream.next()).is_some());
        let mut cx = Context::from_waker(Waker::noop());
        let mut dispatched_second_turn = false;
        for _ in 0..64 {
            match stream.as_mut().poll_next(&mut cx) {
                Poll::Ready(Some(_)) => continue,
                Poll::Pending => {
                    dispatched_second_turn = true;
                    break;
                }
                Poll::Ready(None) => panic!("stream ended unexpectedly before second turn"),
            }
        }
        assert!(
            dispatched_second_turn,
            "expected stream to dispatch a second turn and return Poll::Pending"
        );
        drop(stream);

        let completed = Arc::new(AtomicUsize::new(0));
        let completed_worker = Arc::clone(&completed);
        let done = Gate::new();
        let done_worker = Arc::clone(&done);
        executor.submit(Box::new(move || {
            completed_worker.fetch_add(1, Ordering::Relaxed);
            done_worker.open();
        }));
        done.wait();
        assert_eq!(completed.load(Ordering::Relaxed), 1);
    }

    #[cfg(feature = "mp3")]
    #[test]
    fn dropping_last_executor_inside_waker_does_not_deadlock() {
        use crate::{AudioStream, Mp3BitRate, Mp3Quality};
        use futures::{executor::block_on, stream};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::Wake;

        type BoxedByteStream = Pin<Box<dyn Stream<Item = Vec<u8>> + Send>>;

        struct DropExecutorWaker {
            held: Mutex<Option<BoxedByteStream>>,
            dropped_on_worker: AtomicBool,
            done: Arc<Gate>,
        }

        impl Wake for DropExecutorWaker {
            fn wake(self: Arc<Self>) {
                self.wake_by_ref();
            }

            fn wake_by_ref(self: &Arc<Self>) {
                // Dropping the stream inside wake() drops the last Executor/Pool handle
                // from the worker thread itself; Pool::drop must not self-join.
                let stream = self.held.lock().unwrap().take();
                assert!(stream.is_some(), "expected worker to hold the last stream");
                assert!(
                    thread::current()
                        .name()
                        .is_some_and(|name| name.starts_with("crime-worker-"))
                );
                drop(stream);
                self.dropped_on_worker.store(true, Ordering::Release);
                self.done.open();
            }
        }

        let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
        let started = Gate::new();
        let release = ReleaseOnDrop(Gate::new());

        let started_worker = Arc::clone(&started);
        let release_worker = Arc::clone(&release.0);
        executor.submit(Box::new(move || {
            started_worker.open();
            release_worker.wait();
        }));
        started.wait();

        let samples: Vec<f32> = (0..4_800).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();
        let mut out = block_on(
            AudioStream::new(24_000, stream::iter(samples))
                .with_executor(executor)
                .commit(
                    24_000,
                    1.0,
                    AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good),
                ),
        );

        let done = Gate::new();
        let drop_waker = Arc::new(DropExecutorWaker {
            held: Mutex::new(None),
            dropped_on_worker: AtomicBool::new(false),
            done: Arc::clone(&done),
        });
        let waker = Waker::from(Arc::clone(&drop_waker));
        assert!(matches!(
            out.as_mut().poll_next(&mut Context::from_waker(&waker)),
            Poll::Pending
        ));

        // Transfer the last stream (and thus the last Pool handle) to the waker
        // BEFORE releasing the worker so wake() is guaranteed to drop Pool on the worker.
        *drop_waker.held.lock().unwrap() = Some(out);
        drop(waker);
        release.release();

        done.wait();
        assert!(drop_waker.dropped_on_worker.load(Ordering::Acquire));
    }
}
