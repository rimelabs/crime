//! Resampling mono audio as it arrives.

use audioadapter_buffers::direct::SequentialSlice;
use rubato::{Fft, FixedSync, Resampler, WindowFunction};

/// Resamples mono audio as it arrives, in chunks of 20 ms of input, and
/// drops the FFT resampler's delay, so the first sample out lines up with the
/// first sample in. [`AudioStream`](crate::AudioStream) and
/// `ResamplingG711MuLawDecoder` share it, so both resample alike.
pub(crate) struct ChunkedResampler {
    resampler: Fft<f32>,
    /// The input samples short of the next whole chunk.
    pending: Vec<f32>,
    /// The resampler's delay still to drop, in output samples.
    delay: usize,
}

impl ChunkedResampler {
    /// A resampler from `input_rate` to `output_rate`, in Hz.
    pub(crate) fn new(input_rate: u32, output_rate: u32) -> Self {
        let chunk_size = (20 * input_rate / 1000) as usize;
        let resampler = Fft::<f32>::new_custom(
            input_rate as usize,
            output_rate as usize,
            chunk_size,
            1,
            1,
            WindowFunction::BlackmanHarris2,
            FixedSync::Both,
        )
        .expect("creating resampler");
        Self {
            delay: resampler.output_delay(),
            pending: Vec::with_capacity(resampler.input_frames_max()),
            resampler,
        }
    }

    /// Takes `samples`, the audio's next, and appends to `output` what the
    /// whole chunks they complete resample to. The rest waits for later
    /// samples or for [`Self::flush`].
    pub(crate) fn push(&mut self, samples: impl IntoIterator<Item = f32>, output: &mut Vec<f32>) {
        self.pending.extend(samples);
        while self.pending.len() >= self.resampler.input_frames_next() {
            self.resample_chunk(output);
        }
    }

    /// Fills the chunk pending out with silence and appends to `output` what
    /// it resamples to: the input's last samples, and the start of the silence
    /// after them.
    pub(crate) fn flush(&mut self, output: &mut Vec<f32>) {
        let frames = self.resampler.input_frames_next();
        self.pending.resize(frames, 0.0);
        self.resample_chunk(output);
    }

    /// Resamples the chunk at the front of the pending samples.
    fn resample_chunk(&mut self, output: &mut Vec<f32>) {
        let frames = self.resampler.input_frames_next();
        let room = self.resampler.output_frames_next();
        let start = output.len();
        output.resize(start + room, 0.0);
        let input = SequentialSlice::new(&self.pending[..frames], 1, frames)
            .expect("a whole chunk of one channel");
        let mut resampled =
            SequentialSlice::new_mut(&mut output[start..], 1, room).expect("room of one channel");
        let (_, produced) = self
            .resampler
            .process_into_buffer(&input, &mut resampled, None)
            .expect("a whole chunk and room for what it makes");
        output.truncate(start + produced);
        let delayed = self.delay.min(produced);
        output.drain(start..start + delayed);
        self.delay -= delayed;
        self.pending.drain(..frames);
    }
}

#[cfg(all(test, feature = "pcm"))]
mod tests {
    use crate::{AudioFormat, AudioStream, LinearPcmEncoding, PcmEncoding};
    use futures::{StreamExt, executor::block_on, stream};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn float32() -> AudioFormat {
        AudioFormat::Pcm(PcmEncoding::LinearPcm(LinearPcmEncoding::Float32))
    }

    /// `samples` at 16 kHz, as an [`AudioStream`] resamples them to 24 kHz.
    fn resampled(samples: Vec<f32>) -> Vec<f32> {
        let bytes: Vec<u8> = block_on(async {
            AudioStream::new(16_000, stream::iter(samples))
                .commit(24_000, 1.0, float32())
                .await
                .flat_map(stream::iter)
                .collect()
                .await
        });
        bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    /// Where `samples` are loudest.
    fn loudest(samples: &[f32]) -> usize {
        (0..samples.len())
            .max_by(|&a, &b| samples[a].abs().total_cmp(&samples[b].abs()))
            .unwrap()
    }

    #[test]
    fn an_audio_stream_resamples_its_first_and_last_samples_in_time() {
        // Five 20 ms chunks and 100 samples of a sixth, which only the
        // silence at the end completes.
        let mut clicks = vec![0.0; 1_700];
        clicks[20] = 0.5;
        clicks[1_650] = 0.5;
        let heard = resampled(clicks);
        // Three samples at 24 kHz for every two at 16 kHz.
        assert_eq!(loudest(&heard[..1_200]), 30);
        assert_eq!(1_200 + loudest(&heard[1_200..]), 2_475);
    }

    /// Sets its flag when dropped.
    struct DropFlag(Arc<AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn an_audio_stream_drops_its_input_when_the_input_ends() {
        let dropped = Arc::new(AtomicBool::new(false));
        let flag = DropFlag(dropped.clone());
        // An input that owns something, as a caller's channel or model would.
        let input = stream::iter(vec![0.0; 100]).map(move |sample| {
            let _owned = &flag;
            sample
        });
        block_on(async {
            let mut bytes = AudioStream::new(16_000, input)
                .commit(96_000, 1.0, float32())
                .await;
            // 100 samples are short of a chunk, so all the output comes after
            // the input ends: 960 samples at 96 kHz, which the encoder yields
            // 512 at a time.
            assert_eq!(bytes.next().await.map(|chunk| chunk.len()), Some(4 * 512));
            assert!(dropped.load(Ordering::SeqCst), "the input outlived its end");
        });
    }
}
