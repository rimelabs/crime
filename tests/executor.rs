use std::num::NonZeroUsize;

use crime::Executor;
#[cfg(any(
    feature = "pcm",
    feature = "wav",
    feature = "mp3",
    feature = "ogg",
    feature = "webm"
))]
use crime::{AudioFormat, AudioStream};
#[cfg(any(
    feature = "pcm",
    feature = "wav",
    feature = "mp3",
    feature = "ogg",
    feature = "webm"
))]
use futures::{StreamExt, executor::block_on, stream};

#[cfg(any(
    feature = "pcm",
    feature = "wav",
    feature = "mp3",
    feature = "ogg",
    feature = "webm"
))]
const INPUT_SAMPLE_RATE: u32 = 24_000;

#[cfg(any(
    feature = "pcm",
    feature = "wav",
    feature = "mp3",
    feature = "ogg",
    feature = "webm"
))]
fn sine_samples(sample_count: usize) -> Vec<f32> {
    (0..sample_count)
        .map(|i| ((i as f32 * 0.137).sin() * 0.8).clamp(-1.0, 1.0))
        .collect()
}

#[cfg(any(
    feature = "pcm",
    feature = "wav",
    feature = "mp3",
    feature = "ogg",
    feature = "webm"
))]
fn collect_inline(
    samples: Vec<f32>,
    input_rate: u32,
    output_rate: u32,
    time_scale: f32,
    format: AudioFormat,
) -> Vec<u8> {
    block_on(async {
        AudioStream::new(input_rate, stream::iter(samples))
            .commit(output_rate, time_scale, format)
            .await
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .flatten()
            .collect()
    })
}

#[cfg(any(
    feature = "pcm",
    feature = "wav",
    feature = "mp3",
    feature = "ogg",
    feature = "webm"
))]
fn collect_offloaded(
    executor: &Executor,
    samples: Vec<f32>,
    input_rate: u32,
    output_rate: u32,
    time_scale: f32,
    format: AudioFormat,
) -> Vec<u8> {
    block_on(async {
        AudioStream::new(input_rate, stream::iter(samples))
            .with_executor(executor.clone())
            .commit(output_rate, time_scale, format)
            .await
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .flatten()
            .collect()
    })
}

#[test]
fn executor_create_clone_and_shutdown_lifecycle() {
    for threads in [1, 2, 4] {
        let count = NonZeroUsize::new(threads).unwrap();
        let executor = Executor::try_new(count).unwrap();
        let cloned = executor.clone();
        assert_eq!(executor.num_threads(), count);
        assert_eq!(cloned.num_threads(), count);
        drop(cloned);
        drop(executor);
    }
}

#[cfg(feature = "pcm")]
#[test]
fn bit_exact_parity_for_pcm_and_mulaw() {
    use crime::{LinearPcmEncoding, PcmEncoding};

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    let samples = sine_samples(24_000);

    let formats = [
        AudioFormat::Pcm(PcmEncoding::LinearPcm(LinearPcmEncoding::Int16)),
        AudioFormat::Pcm(PcmEncoding::LinearPcm(LinearPcmEncoding::Float16)),
        AudioFormat::Pcm(PcmEncoding::LinearPcm(LinearPcmEncoding::Float32)),
        AudioFormat::Pcm(PcmEncoding::G711MuLaw),
    ];

    let configs = [
        (INPUT_SAMPLE_RATE, 1.0f32),
        (INPUT_SAMPLE_RATE, 0.8),
        (16_000, 1.0),
        (8_000, 1.25),
    ];

    for format in formats {
        for (output_rate, time_scale) in configs {
            let expected = collect_inline(
                samples.clone(),
                INPUT_SAMPLE_RATE,
                output_rate,
                time_scale,
                format.clone(),
            );
            let actual = collect_offloaded(
                &executor,
                samples.clone(),
                INPUT_SAMPLE_RATE,
                output_rate,
                time_scale,
                format.clone(),
            );
            assert_eq!(
                actual, expected,
                "PCM mismatch for format={format:?}, out_rate={output_rate}, scale={time_scale}"
            );
            assert!(!actual.is_empty());
        }

        // Empty and very short inputs must match bit-for-bit as well.
        for short_len in [0usize, 10] {
            let short = sine_samples(short_len);
            let expected = collect_inline(
                short.clone(),
                INPUT_SAMPLE_RATE,
                16_000,
                0.85,
                format.clone(),
            );
            let actual = collect_offloaded(
                &executor,
                short,
                INPUT_SAMPLE_RATE,
                16_000,
                0.85,
                format.clone(),
            );
            assert_eq!(actual, expected);
        }
    }
}

#[cfg(feature = "wav")]
#[test]
fn bit_exact_parity_for_wav() {
    use crime::LinearPcmEncoding;

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    let samples = sine_samples(24_000);

    for encoding in [
        LinearPcmEncoding::Int16,
        LinearPcmEncoding::Float16,
        LinearPcmEncoding::Float32,
    ] {
        let format = AudioFormat::Wav(encoding);
        for (output_rate, time_scale) in [
            (INPUT_SAMPLE_RATE, 1.0f32),
            (16_000, 1.0),
            (INPUT_SAMPLE_RATE, 0.75),
            (16_000, 1.2),
        ] {
            let expected = collect_inline(
                samples.clone(),
                INPUT_SAMPLE_RATE,
                output_rate,
                time_scale,
                format.clone(),
            );
            let actual = collect_offloaded(
                &executor,
                samples.clone(),
                INPUT_SAMPLE_RATE,
                output_rate,
                time_scale,
                format.clone(),
            );
            assert_eq!(
                actual, expected,
                "WAV mismatch for format={format:?}, out_rate={output_rate}, scale={time_scale}"
            );
            assert!(actual.starts_with(b"RIFF"));
        }

        // Empty input matches inline bit-for-bit (both resampled and same-rate header-only).
        let expected_empty =
            collect_inline(Vec::new(), INPUT_SAMPLE_RATE, 16_000, 1.0, format.clone());
        let actual_empty = collect_offloaded(
            &executor,
            Vec::new(),
            INPUT_SAMPLE_RATE,
            16_000,
            1.0,
            format.clone(),
        );
        assert_eq!(actual_empty, expected_empty);
        assert!(actual_empty.starts_with(b"RIFF"));

        let same_rate_empty = collect_offloaded(
            &executor,
            Vec::new(),
            INPUT_SAMPLE_RATE,
            INPUT_SAMPLE_RATE,
            1.0,
            format,
        );
        assert_eq!(same_rate_empty.len(), 44);
        assert!(same_rate_empty.starts_with(b"RIFF"));
    }
}

#[cfg(feature = "mp3")]
#[test]
fn bit_exact_parity_for_mp3() {
    use crime::{Mp3BitRate, Mp3Quality};

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    // 4 seconds of audio spans many bounded turns.
    let samples = sine_samples(96_000);
    let format = AudioFormat::Mp3(Mp3BitRate::Kbps192, Mp3Quality::Best);

    for (output_rate, time_scale) in [
        (INPUT_SAMPLE_RATE, 1.0f32),
        (INPUT_SAMPLE_RATE, 0.8),
        (16_000, 1.0),
        (48_000, 1.2),
    ] {
        let expected = collect_inline(
            samples.clone(),
            INPUT_SAMPLE_RATE,
            output_rate,
            time_scale,
            format.clone(),
        );
        let actual = collect_offloaded(
            &executor,
            samples.clone(),
            INPUT_SAMPLE_RATE,
            output_rate,
            time_scale,
            format.clone(),
        );
        assert_eq!(
            actual, expected,
            "MP3 mismatch for out_rate={output_rate}, scale={time_scale}"
        );
        assert!(!actual.is_empty());
    }

    // Non-multiple turn boundary lengths (max_turn_samples +/- 1 at 24 kHz) must
    // also produce bit-exact MP3 output.
    for len in [4_799usize, 4_800, 4_801, 9_599, 9_601] {
        let edge_samples = sine_samples(len);
        let expected = collect_inline(
            edge_samples.clone(),
            INPUT_SAMPLE_RATE,
            INPUT_SAMPLE_RATE,
            1.0,
            format.clone(),
        );
        let actual = collect_offloaded(
            &executor,
            edge_samples,
            INPUT_SAMPLE_RATE,
            INPUT_SAMPLE_RATE,
            1.0,
            format.clone(),
        );
        assert_eq!(actual, expected, "MP3 mismatch for sample count {len}");
    }

    let expected_empty = collect_inline(
        Vec::new(),
        INPUT_SAMPLE_RATE,
        INPUT_SAMPLE_RATE,
        1.0,
        format.clone(),
    );
    let actual_empty = collect_offloaded(
        &executor,
        Vec::new(),
        INPUT_SAMPLE_RATE,
        INPUT_SAMPLE_RATE,
        1.0,
        format,
    );
    assert_eq!(actual_empty, expected_empty);
}

#[cfg(feature = "ogg")]
#[test]
fn bit_exact_parity_for_ogg_opus() {
    use crime::{OggContainer, OpusApplication, OpusBitrate};

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    let samples = sine_samples(36_000);
    let format = AudioFormat::Ogg(OggContainer::Opus(
        OpusApplication::Voip,
        OpusBitrate::Bits(32_000),
    ));

    for (output_rate, time_scale) in [(INPUT_SAMPLE_RATE, 1.0f32), (16_000, 0.85), (48_000, 1.15)] {
        let expected = collect_inline(
            samples.clone(),
            INPUT_SAMPLE_RATE,
            output_rate,
            time_scale,
            format.clone(),
        );
        let actual = collect_offloaded(
            &executor,
            samples.clone(),
            INPUT_SAMPLE_RATE,
            output_rate,
            time_scale,
            format.clone(),
        );
        assert_eq!(
            actual, expected,
            "Ogg/Opus mismatch for out_rate={output_rate}, scale={time_scale}"
        );
        assert!(actual.starts_with(b"OggS"));
    }

    let expected_empty = collect_inline(
        Vec::new(),
        INPUT_SAMPLE_RATE,
        INPUT_SAMPLE_RATE,
        1.0,
        format.clone(),
    );
    let actual_empty = collect_offloaded(
        &executor,
        Vec::new(),
        INPUT_SAMPLE_RATE,
        INPUT_SAMPLE_RATE,
        1.0,
        format,
    );
    assert_eq!(actual_empty, expected_empty);
    assert!(actual_empty.starts_with(b"OggS"));
}

#[cfg(feature = "webm")]
#[test]
fn bit_exact_parity_for_webm_opus() {
    use crime::{OpusApplication, OpusBitrate, WebmContainer};

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    let samples = sine_samples(36_000);
    let format = AudioFormat::Webm(WebmContainer::Opus(
        OpusApplication::Audio,
        OpusBitrate::Bits(32_000),
    ));

    for (output_rate, time_scale) in [(INPUT_SAMPLE_RATE, 1.0f32), (16_000, 0.9), (48_000, 1.1)] {
        let expected = collect_inline(
            samples.clone(),
            INPUT_SAMPLE_RATE,
            output_rate,
            time_scale,
            format.clone(),
        );
        let actual = collect_offloaded(
            &executor,
            samples.clone(),
            INPUT_SAMPLE_RATE,
            output_rate,
            time_scale,
            format.clone(),
        );
        assert_eq!(
            actual, expected,
            "WebM/Opus mismatch for out_rate={output_rate}, scale={time_scale}"
        );
        assert!(!actual.is_empty());
    }

    let expected_empty = collect_inline(
        Vec::new(),
        INPUT_SAMPLE_RATE,
        INPUT_SAMPLE_RATE,
        1.0,
        format.clone(),
    );
    let actual_empty = collect_offloaded(
        &executor,
        Vec::new(),
        INPUT_SAMPLE_RATE,
        INPUT_SAMPLE_RATE,
        1.0,
        format,
    );
    assert_eq!(actual_empty, expected_empty);
    assert!(!actual_empty.is_empty());
}

#[cfg(feature = "mp3")]
#[test]
fn non_static_borrowed_stream_works_with_executor() {
    use crime::{Mp3BitRate, Mp3Quality};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    let samples = sine_samples(36_000);
    let format = AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good);
    let expected = collect_inline(
        samples.clone(),
        INPUT_SAMPLE_RATE,
        16_000,
        0.85,
        format.clone(),
    );

    let consumed = AtomicUsize::new(0);
    let borrowed = stream::iter(samples.iter().copied()).inspect(|_| {
        consumed.fetch_add(1, Ordering::Relaxed);
    });

    let actual: Vec<u8> = block_on(async {
        AudioStream::new(INPUT_SAMPLE_RATE, borrowed)
            .with_executor(executor)
            .commit(16_000, 0.85, format)
            .await
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .flatten()
            .collect()
    });

    assert_eq!(consumed.load(Ordering::Relaxed), samples.len());
    assert_eq!(actual, expected);
}

#[cfg(feature = "mp3")]
#[test]
fn many_idle_streams_do_not_starve_active_work() {
    use crime::{Mp3BitRate, Mp3Quality};
    use futures::channel::mpsc;
    use std::task::{Context, Poll, Waker};

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    let format = AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good);
    let samples = sine_samples(24_000);
    let expected = collect_inline(
        samples.clone(),
        INPUT_SAMPLE_RATE,
        16_000,
        0.8,
        format.clone(),
    );

    // Open 64 idle streams on a 2-thread executor and poll every one of them
    // while their upstream channels are still empty.
    let mut senders = Vec::with_capacity(64);
    let mut idle_streams = Vec::with_capacity(64);
    for _ in 0..64 {
        let (tx, rx) = mpsc::unbounded::<Vec<f32>>();
        let flat = rx.flat_map(stream::iter);
        let mut out = block_on(
            AudioStream::new(INPUT_SAMPLE_RATE, flat)
                .with_executor(executor.clone())
                .commit(16_000, 0.8, format.clone()),
        );
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(out.as_mut().poll_next(&mut cx), Poll::Pending));
        senders.push(tx);
        idle_streams.push(out);
    }

    // Active stream must finish without being starved by the 64 open idle streams.
    let active = collect_offloaded(
        &executor,
        samples.clone(),
        INPUT_SAMPLE_RATE,
        16_000,
        0.8,
        format,
    );
    assert_eq!(active, expected);

    // Feeding several previously idle streams in small async chunks must also
    // produce bit-exact output.
    for (tx, out) in senders.into_iter().zip(idle_streams).take(4) {
        for chunk in samples.chunks(960) {
            tx.unbounded_send(chunk.to_vec()).unwrap();
        }
        drop(tx);
        let bytes: Vec<u8> = block_on(out.collect::<Vec<_>>())
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(bytes, expected);
    }
}

#[cfg(feature = "mp3")]
#[test]
fn single_thread_async_executor_stays_responsive_during_heavy_dsp() {
    use crime::{Mp3BitRate, Mp3Quality};
    use futures::channel::mpsc;
    use futures::executor::LocalPool;
    use futures::task::LocalSpawnExt;
    use std::cell::Cell;
    use std::rc::Rc;

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    let samples = sine_samples(72_000);
    let format = AudioFormat::Mp3(Mp3BitRate::Kbps192, Mp3Quality::Best);
    let expected = collect_inline(
        samples.clone(),
        INPUT_SAMPLE_RATE,
        16_000,
        0.75,
        format.clone(),
    );

    let mut pool = LocalPool::new();
    let spawner = pool.spawner();

    let (ping_tx, mut ping_rx) = mpsc::unbounded::<usize>();
    let dsp_done = Rc::new(Cell::new(false));
    let dsp_done_for_dsp = Rc::clone(&dsp_done);
    let dsp_output = Rc::new(std::cell::RefCell::new(Vec::new()));
    let dsp_output_for_dsp = Rc::clone(&dsp_output);

    spawner
        .spawn_local(async move {
            let mut out = AudioStream::new(INPUT_SAMPLE_RATE, stream::iter(samples))
                .with_executor(executor)
                .commit(16_000, 0.75, format)
                .await;
            let mut bytes = Vec::new();
            while let Some(chunk) = out.next().await {
                bytes.extend_from_slice(&chunk);
                let _ = ping_tx.unbounded_send(bytes.len());
            }
            *dsp_output_for_dsp.borrow_mut() = bytes;
            dsp_done_for_dsp.set(true);
        })
        .unwrap();

    let dsp_done_for_ping = Rc::clone(&dsp_done);
    let interleaved_pings = Rc::new(Cell::new(0usize));
    let interleaved_for_task = Rc::clone(&interleaved_pings);
    spawner
        .spawn_local(async move {
            while ping_rx.next().await.is_some() {
                if !dsp_done_for_ping.get() {
                    interleaved_for_task.set(interleaved_for_task.get() + 1);
                }
            }
        })
        .unwrap();

    pool.run();

    assert!(dsp_done.get());
    assert!(
        interleaved_pings.get() > 1,
        "expected sibling task to observe chunks while DSP was still running (got {})",
        interleaved_pings.get()
    );
    assert_eq!(*dsp_output.borrow(), expected);
}

#[cfg(feature = "mp3")]
#[test]
fn concurrent_active_streams_share_bounded_pool_bit_exact() {
    use crime::{Mp3BitRate, Mp3Quality};
    use futures::future::join_all;

    let executor = Executor::try_new(NonZeroUsize::new(2).unwrap()).unwrap();
    let format = AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good);

    let cases: Vec<(Vec<f32>, u32, f32)> = (0..8)
        .map(|idx| {
            let len = 18_000 + idx * 1_237;
            let out_rate = if idx % 2 == 0 { 16_000 } else { 24_000 };
            let scale = if idx % 3 == 0 { 0.85 } else { 1.15 };
            (sine_samples(len), out_rate, scale)
        })
        .collect();

    let expected: Vec<Vec<u8>> = cases
        .iter()
        .map(|(samples, out_rate, scale)| {
            collect_inline(
                samples.clone(),
                INPUT_SAMPLE_RATE,
                *out_rate,
                *scale,
                format.clone(),
            )
        })
        .collect();

    let actual: Vec<Vec<u8>> = block_on(join_all(cases.into_iter().map(
        |(samples, out_rate, scale)| {
            let executor = executor.clone();
            let format = format.clone();
            async move {
                AudioStream::new(INPUT_SAMPLE_RATE, stream::iter(samples))
                    .with_executor(executor)
                    .commit(out_rate, scale, format)
                    .await
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .flatten()
                    .collect()
            }
        },
    )));

    assert_eq!(actual, expected);
}

#[cfg(feature = "mp3")]
#[test]
fn stream_completes_after_original_executor_handle_is_dropped() {
    use crime::{Mp3BitRate, Mp3Quality};

    let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
    let samples = sine_samples(24_000);
    let format = AudioFormat::Mp3(Mp3BitRate::Kbps128, Mp3Quality::Good);
    let expected = collect_inline(
        samples.clone(),
        INPUT_SAMPLE_RATE,
        16_000,
        0.9,
        format.clone(),
    );

    let out = block_on(
        AudioStream::new(INPUT_SAMPLE_RATE, stream::iter(samples))
            .with_executor(executor)
            .commit(16_000, 0.9, format),
    );
    // Original executor was moved into AudioStream; once `out` is driven to
    // completion and dropped, the pool shuts down cleanly.
    let actual: Vec<u8> = block_on(out.collect::<Vec<_>>())
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(actual, expected);
}

#[cfg(feature = "ogg")]
#[test]
fn early_opus_encoder_error_terminates_offloaded_stream_like_inline() {
    use crime::{OggContainer, OpusApplication, OpusBitrate};

    let executor = Executor::try_new(NonZeroUsize::new(1).unwrap()).unwrap();
    // 22,050 Hz is not a valid Opus sample rate, so Opus terminates the stream early.
    let samples = sine_samples(24_000);
    let format = AudioFormat::Ogg(OggContainer::Opus(
        OpusApplication::Voip,
        OpusBitrate::Bits(32_000),
    ));

    let expected = collect_inline(samples.clone(), 22_050, 22_050, 1.0, format.clone());
    let actual = collect_offloaded(&executor, samples, 22_050, 22_050, 1.0, format);
    assert_eq!(actual, expected);
}
