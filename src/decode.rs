//! Decoding headerless audio into linear PCM as it arrives.

use std::f64::consts::PI;
use std::sync::LazyLock;

use audio_codec_algorithms::decode_ulaw;

use crate::resample::ChunkedResampler;

/// μ-law's rate, as telephony carries it.
const MU_LAW_SAMPLE_RATE: u32 = 8_000;

/// The interpolation filter's delay, in 8 kHz samples: 3 ms.
const DELAY: usize = 24;
/// The 8 kHz samples each interpolated 16 kHz sample is made from.
const TAPS: usize = 2 * DELAY;

/// The weights that interpolate a 16 kHz sample between the 8 kHz samples
/// `TAPS / 2` before and after it, oldest first: the odd phase of a
/// half-band low-pass at 4 kHz, a Blackman-windowed sinc of `2 * TAPS + 1`
/// taps at 16 kHz, scaled to unit gain.
static WEIGHTS: LazyLock<[f32; TAPS]> = LazyLock::new(|| {
    let span = (2 * TAPS) as f64;
    let weight = |tap: usize| {
        // Every odd tap of the prototype: its distance from the centre, in
        // 8 kHz samples, is a half-integer.
        let prototype_tap = (2 * tap + 1) as f64;
        let offset = (prototype_tap - span / 2.0) / 2.0;
        let sinc = (PI * offset).sin() / (PI * offset);
        let phase = 2.0 * PI * prototype_tap / span;
        sinc * (0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos())
    };
    let total: f64 = (0..TAPS).map(weight).sum();
    std::array::from_fn(|tap| (weight(tap) / total) as f32)
});

/// Decodes G.711 μ-law at 8 kHz, as telephony carries it, into 16 kHz
/// linear PCM: `i16` samples, little-endian.
///
/// Unlike [`AudioStream`](crate::AudioStream) it is synchronous and holds
/// nothing back, so a caller can keep the audio in order with its other
/// events: each byte gives two samples at once, 3 ms late. Every sample is
/// kept and one is interpolated after it by a half-band low-pass at 4 kHz.
pub struct G711MuLawDecoder {
    /// The last `TAPS - 1` samples decoded, oldest first.
    history: Vec<f32>,
}

impl Default for G711MuLawDecoder {
    fn default() -> Self {
        Self {
            history: vec![0.0; TAPS - 1],
        }
    }
}

impl G711MuLawDecoder {
    /// The rate of the PCM it makes.
    pub const OUTPUT_SAMPLE_RATE: u32 = 16_000;

    /// The PCM for `codes`, the stream's next bytes.
    pub fn decode(&mut self, codes: &[u8]) -> Vec<u8> {
        let history = &mut self.history;
        history.extend(codes.iter().map(|&code| f32::from(decode_ulaw(code))));
        let mut pcm = Vec::with_capacity(4 * codes.len());
        for window in history.windows(TAPS) {
            let kept = window[TAPS - 1 - DELAY];
            let between: f32 = window
                .iter()
                .zip(WEIGHTS.iter())
                .map(|(sample, weight)| sample * weight)
                .sum();
            push_pcm16(&mut pcm, kept);
            push_pcm16(&mut pcm, between);
        }
        history.drain(..history.len() - (TAPS - 1));
        pcm
    }
}

/// Decodes a caller's headerless audio into 16 kHz linear PCM as it arrives:
/// `i16` samples, little-endian, mono. Like [`G711MuLawDecoder`] it holds
/// nothing back, so a caller can keep the audio in order with its other
/// events.
pub enum PcmDecoder {
    /// The audio is 16 kHz PCM16 already, and passes through as it is.
    Int16,
    /// The audio is G.711 μ-law at 8 kHz.
    G711MuLaw(G711MuLawDecoder),
}

impl PcmDecoder {
    /// The PCM for `audio`, the stream's next bytes.
    pub fn decode(&mut self, audio: Vec<u8>) -> Vec<u8> {
        match self {
            Self::Int16 => audio,
            Self::G711MuLaw(decoder) => decoder.decode(&audio),
        }
    }
}

/// Decodes G.711 μ-law at 8 kHz into linear PCM at another rate: `i16`
/// samples, little-endian, mono.
///
/// It decodes as [`G711MuLawDecoder`] does, then resamples as
/// [`AudioStream`](crate::AudioStream) does, without the resampler's delay:
/// the audio is 3 ms late, as the decoder's is.
///
/// Unlike [`G711MuLawDecoder`] it holds audio back. The resampler works in
/// chunks of 20 ms or more, and its delay is about half a chunk, so the PCM
/// returned can trail the μ-law taken by up to a chunk and a half: just under
/// 30 ms at 8, 16, 22.05, 24, 44.1 or 48 kHz, and just under 60 ms at
/// 11.025 kHz, whose chunks are 40 ms. Callers must append
/// [`Self::finish`] after the stream's last bytes to get the rest.
pub struct ResamplingG711MuLawDecoder {
    decoder: G711MuLawDecoder,
    /// From the decoder's rate to the output's.
    resampler: ChunkedResampler,
    output_sample_rate: u32,
    /// The μ-law bytes taken: `u64`, so that a long stream counts right on
    /// 32-bit targets too.
    codes_taken: u64,
    /// The samples given back.
    samples_given: u64,
}

impl ResamplingG711MuLawDecoder {
    /// A decoder whose PCM is at `output_sample_rate`, in Hz.
    ///
    /// # Panics
    ///
    /// If `output_sample_rate` is 0, as [`AudioStream`](crate::AudioStream)
    /// does when asked to resample to or from 0 Hz.
    pub fn new(output_sample_rate: u32) -> Self {
        Self {
            decoder: G711MuLawDecoder::default(),
            resampler: ChunkedResampler::new(
                G711MuLawDecoder::OUTPUT_SAMPLE_RATE,
                output_sample_rate,
            ),
            output_sample_rate,
            codes_taken: 0,
            samples_given: 0,
        }
    }

    /// The PCM that `codes`, the stream's next bytes, complete.
    pub fn decode(&mut self, codes: &[u8]) -> Vec<u8> {
        self.codes_taken += codes.len() as u64;
        let pcm = self.decoder.decode(codes);
        let samples = pcm
            .chunks_exact(2)
            .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])));
        let mut resampled = Vec::new();
        self.resampler.push(samples, &mut resampled);
        self.give(&resampled)
    }

    /// The rest of the stream's PCM. With it, the PCM plays as long as the
    /// μ-law it was given, to the sample: `output_sample_rate / 8000`
    /// samples a byte, rounded down over the whole stream.
    pub fn finish(mut self) -> Vec<u8> {
        let samples = samples_spanning(self.codes_taken, self.output_sample_rate);
        // What is left is less than a few chunks, so it fits a `usize`.
        let samples_left = (samples - self.samples_given) as usize;
        let mut resampled = Vec::new();
        while resampled.len() < samples_left {
            // Silence pushes the last samples through the resampler.
            self.resampler.flush(&mut resampled);
        }
        resampled.truncate(samples_left);
        self.give(&resampled)
    }

    /// `samples` as PCM, counted as given.
    fn give(&mut self, samples: &[f32]) -> Vec<u8> {
        self.samples_given += samples.len() as u64;
        let mut pcm = Vec::with_capacity(2 * samples.len());
        for &sample in samples {
            push_pcm16(&mut pcm, sample);
        }
        pcm
    }
}

/// The samples at `sample_rate` that last as long as `codes` μ-law bytes,
/// rounded down. The product is taken in `u128`: it outgrows `u64` long
/// before the samples do.
fn samples_spanning(codes: u64, sample_rate: u32) -> u64 {
    let samples = u128::from(codes) * u128::from(sample_rate) / u128::from(MU_LAW_SAMPLE_RATE);
    samples as u64
}

/// Appends `sample`, on `i16`'s scale, to `pcm` as a little-endian `i16`,
/// rounded and clipped.
fn push_pcm16(pcm: &mut Vec<u8>, sample: f32) {
    let sample = sample
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX));
    pcm.extend_from_slice(&(sample as i16).to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use audio_codec_algorithms::encode_ulaw;

    fn mu_law_tone(hz: f64, seconds: f64, amplitude: f64) -> Vec<u8> {
        let samples = (seconds * f64::from(MU_LAW_SAMPLE_RATE)) as usize;
        (0..samples)
            .map(|n| {
                let phase = 2.0 * PI * hz * n as f64 / f64::from(MU_LAW_SAMPLE_RATE);
                encode_ulaw((amplitude * phase.sin()).round() as i16)
            })
            .collect()
    }

    fn pcm16(pcm: &[u8]) -> Vec<f64> {
        pcm.chunks_exact(2)
            .map(|pair| f64::from(i16::from_le_bytes([pair[0], pair[1]])))
            .collect()
    }

    fn decoded(codes: &[u8]) -> Vec<f64> {
        pcm16(&G711MuLawDecoder::default().decode(codes))
    }

    /// The PCM a [`ResamplingG711MuLawDecoder`] makes at `rate` of `codes`,
    /// taken `piece` bytes at a time.
    fn resampled(codes: &[u8], piece: usize, rate: u32) -> Vec<u8> {
        let mut decoder = ResamplingG711MuLawDecoder::new(rate);
        let mut pcm: Vec<u8> = codes
            .chunks(piece)
            .flat_map(|piece| decoder.decode(piece))
            .collect();
        pcm.extend(decoder.finish());
        pcm
    }

    /// The longest that the PCM a [`ResamplingG711MuLawDecoder`] makes at
    /// `rate` trails the μ-law it is given a byte at a time, in seconds.
    fn longest_held(rate: u32) -> f64 {
        let mut decoder = ResamplingG711MuLawDecoder::new(rate);
        let mut samples_given = 0;
        let mut longest: f64 = 0.0;
        for (codes_taken, code) in (1..).zip(mu_law_tone(1000.0, 1.0, 8000.0)) {
            samples_given += decoder.decode(&[code]).len() / 2;
            let taken = f64::from(codes_taken) / f64::from(MU_LAW_SAMPLE_RATE);
            let given = samples_given as f64 / f64::from(rate);
            longest = longest.max(taken - given);
        }
        longest
    }

    /// Where `samples` are loudest.
    fn loudest(samples: &[f64]) -> usize {
        (0..samples.len())
            .max_by(|&a, &b| samples[a].abs().total_cmp(&samples[b].abs()))
            .unwrap()
    }

    /// The level of `samples`, at `rate`, at `hz`, in dB relative to
    /// `amplitude`, by correlation over their middle, clear of the filter's
    /// start and end.
    fn level(samples: &[f64], rate: u32, hz: f64, amplitude: f64) -> f64 {
        let middle = &samples[samples.len() / 4..samples.len() * 3 / 4];
        let rate = f64::from(rate);
        let (mut real, mut imaginary) = (0.0, 0.0);
        for (n, sample) in middle.iter().enumerate() {
            let phase = 2.0 * PI * hz * n as f64 / rate;
            real += sample * phase.cos();
            imaginary += sample * phase.sin();
        }
        20.0 * (2.0 * real.hypot(imaginary) / middle.len() as f64 / amplitude).log10()
    }

    #[test]
    fn each_byte_gives_two_samples_at_once() {
        let mut decoder = G711MuLawDecoder::default();
        assert_eq!(decoder.decode(&[0xFF; 3]).len(), 3 * 2 * 2);
        assert!(decoder.decode(&[]).is_empty());
    }

    #[test]
    fn the_telephone_band_passes_and_its_image_does_not() {
        let rate = G711MuLawDecoder::OUTPUT_SAMPLE_RATE;
        for hz in [1000.0, 3400.0] {
            let gain = level(&decoded(&mu_law_tone(hz, 1.0, 8000.0)), rate, hz, 8000.0);
            assert!(gain.abs() < 0.2, "{hz} Hz: {gain} dB");
        }
        // Upsampling mirrors a tone around 4 kHz: 3 kHz to 5 kHz, which the
        // filter's window keeps far down.
        let image = level(
            &decoded(&mu_law_tone(3000.0, 1.0, 8000.0)),
            rate,
            5000.0,
            8000.0,
        );
        assert!(image < -60.0, "{image} dB");
    }

    #[test]
    fn the_output_does_not_depend_on_how_the_input_is_split() {
        let codes = mu_law_tone(440.0, 0.1, 12000.0);
        let whole = G711MuLawDecoder::default().decode(&codes);
        let mut decoder = G711MuLawDecoder::default();
        let mut split = Vec::new();
        let mut rest = codes.as_slice();
        for size in [1, 7, 0, 160, 3].into_iter().cycle() {
            if rest.is_empty() {
                break;
            }
            let (chunk, after) = rest.split_at(size.min(rest.len()));
            split.extend(decoder.decode(chunk));
            rest = after;
        }
        assert_eq!(split, whole);
    }

    #[test]
    fn the_filter_delays_the_audio_by_three_milliseconds() {
        let mut impulse = vec![encode_ulaw(0); 100];
        impulse[10] = encode_ulaw(16000);
        assert_eq!(loudest(&decoded(&impulse)), 2 * (10 + DELAY));
    }

    #[test]
    fn pcm16_passes_through_and_mu_law_is_decoded_at_once() {
        let audio = vec![1, 2, 3];
        assert_eq!(PcmDecoder::Int16.decode(audio.clone()), audio);
        let mu_law = PcmDecoder::G711MuLaw(G711MuLawDecoder::default()).decode(audio.clone());
        assert_eq!(mu_law, G711MuLawDecoder::default().decode(&audio));
    }

    #[test]
    fn resampled_pcm_plays_as_long_as_the_mu_law_however_it_is_split() {
        let codes = mu_law_tone(1000.0, 1.0, 8000.0);
        let whole = resampled(&codes, codes.len(), 24_000);
        assert_eq!(whole.len(), 2 * 3 * codes.len());
        for piece in [1, 7, 160, 333] {
            assert!(
                resampled(&codes, piece, 24_000) == whole,
                "{piece} bytes a piece"
            );
        }
        // 44.1 kHz makes 5.5125 samples a byte: the stream rounds down once.
        let codes = &codes[..1001];
        assert_eq!(resampled(codes, 333, 44_100).len(), 2 * 5518);
        assert!(ResamplingG711MuLawDecoder::new(24_000).finish().is_empty());
    }

    #[test]
    fn resampled_pcm_comes_out_as_each_chunk_completes() {
        let codes = mu_law_tone(1000.0, 0.02, 8000.0);
        let mut decoder = ResamplingG711MuLawDecoder::new(24_000);
        // At 24 kHz a chunk is 20 ms: 160 bytes.
        assert!(decoder.decode(&codes[..159]).is_empty());
        // The chunk's 480 samples, less the resampler's 10 ms delay.
        assert_eq!(decoder.decode(&codes[159..]).len(), 2 * 240);
        assert_eq!(decoder.finish().len(), 2 * 240);
    }

    #[test]
    fn resampled_pcm_trails_the_mu_law_by_up_to_a_chunk_and_a_half() {
        for rate in [8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000] {
            let held = longest_held(rate);
            assert!((0.029..0.030).contains(&held), "{rate} Hz: {held} s");
        }
        // 11.025 kHz takes 40 ms chunks.
        let held = longest_held(11_025);
        assert!((0.059..0.060).contains(&held), "{held} s");
    }

    #[test]
    fn stream_lengths_hold_where_bytes_times_rate_pass_u64() {
        let codes = u64::MAX / 24_000 + 1;
        assert_eq!(samples_spanning(codes, 24_000), 3 * codes);
        assert_eq!(samples_spanning(1001, 44_100), 5518);
    }

    #[test]
    fn resampled_pcm_keeps_the_telephone_band_and_not_its_image() {
        let codes = mu_law_tone(1000.0, 1.0, 8000.0);
        let samples = pcm16(&resampled(&codes, 333, 24_000));
        let kept = level(&samples, 24_000, 1000.0, 8000.0);
        assert!(kept.abs() < 0.5, "{kept} dB");
        // 8 kHz mirrors a tone around 4 kHz: 1 kHz to 7 kHz.
        let image = level(&samples, 24_000, 7000.0, 8000.0);
        assert!(image < -50.0, "{image} dB");
    }

    #[test]
    fn resampled_pcm_is_three_milliseconds_late_to_its_last_byte() {
        let mut impulses = vec![encode_ulaw(0); 400];
        impulses[100] = encode_ulaw(16000);
        // Past the resampler's last whole chunk: only finishing gives it.
        impulses[350] = encode_ulaw(16000);
        let heard = pcm16(&resampled(&impulses, 160, 24_000));
        // Three samples a byte, 3 ms late: 72 samples at 24 kHz.
        assert_eq!(loudest(&heard[..600]), 3 * 100 + 72);
        assert_eq!(600 + loudest(&heard[600..]), 3 * 350 + 72);
    }
}
