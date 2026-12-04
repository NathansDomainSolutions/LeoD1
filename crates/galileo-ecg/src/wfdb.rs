//! MIT-BIH Arrhythmia (PhysioNet WFDB) loader.
//!
//! Reads what the MIT-BIH records use: the `.hea` header, format-212 `.dat`
//! signals and MIT-format `.atr` beat annotations, then cuts R-aligned beat
//! windows to feed [`crate::sensor::Wavelet1DSensor`]. MIT-BIH is sampled at
//! 360 Hz; the windows are resampled to the sensor's 250 Hz grid by linear
//! interpolation (a fixed resampling, not a normalisation).
//!
//! Samples are converted to millivolts with the header's own gain and
//! baseline, `(adc − baseline) / gain`: physical units, nothing taken from
//! the data. [`Record::open`] checks every channel against the header's
//! first value and 16-bit checksum, so a decoding error cannot pass
//! silently. Checked on the real records 100 and 119 (`data/mitdb/`,
//! downloaded from physionet.org/files/mitdb/1.0.0/; see
//! `examples/mitdb_report.rs`).

use std::path::Path;
use thiserror::Error;

/// Why a record could not be read.
#[derive(Debug, Error)]
pub enum WfdbError {
    /// File system.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The header could not be understood.
    #[error("bad header: {0}")]
    Header(String),
    /// A signal format other than 212.
    #[error("unsupported signal format {0} (only 212)")]
    Format(u32),
    /// The decoded samples disagree with the header's first value or checksum.
    #[error("channel {channel}: {what} (header {expected}, decoded {got})")]
    Check {
        /// Channel index.
        channel: usize,
        /// Which check.
        what: &'static str,
        /// The header's value.
        expected: i64,
        /// The decoded value.
        got: i64,
    },
}

/// One channel's header line.
#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    /// ADC units per mV.
    pub gain: f64,
    /// ADC value of 0 mV.
    pub baseline: i32,
    /// Lead name (e.g. `MLII`).
    pub name: String,
    /// The first sample's ADC value, if the header gives it.
    pub initial: Option<i32>,
    /// 16-bit checksum of all samples, if the header gives it.
    pub checksum: Option<i16>,
}

/// A record: channels in mV and beat annotations.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// Sampling rate, Hz.
    pub fs: f64,
    /// Channel descriptions.
    pub channels: Vec<Channel>,
    /// `signals[c][i]`: channel `c`, sample `i`, mV.
    pub signals: Vec<Vec<f64>>,
    /// `(sample, code)` of each annotation (MIT codes: 1 = N, 5 = V, …).
    pub annotations: Vec<(usize, u8)>,
}

/// Parse a `.hea` header: `(fs, samples, channels)`.
pub fn parse_header(text: &str) -> Result<(f64, usize, Vec<Channel>), WfdbError> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#'));
    let first: Vec<&str> = lines.next().ok_or_else(|| WfdbError::Header("empty".into()))?.split_whitespace().collect();
    let num = |s: Option<&&str>, what: &str| -> Result<f64, WfdbError> {
        s.and_then(|x| x.split('/').next()).and_then(|x| x.parse().ok()).ok_or_else(|| WfdbError::Header(what.into()))
    };
    let nsig = num(first.get(1), "signal count")? as usize;
    let fs = num(first.get(2), "sampling rate")?;
    let samples = num(first.get(3), "sample count")? as usize;
    let mut channels = Vec::new();
    for _ in 0..nsig {
        let f: Vec<&str> = lines.next().ok_or_else(|| WfdbError::Header("missing signal line".into()))?.split_whitespace().collect();
        let format = num(f.get(1), "format")? as u32;
        if format != 212 {
            return Err(WfdbError::Format(format));
        }
        // `gain(baseline)/units`; without an explicit baseline it is the ADC zero.
        let gain_field = f.get(2).copied().unwrap_or("200");
        let gain = gain_field.split(['(', '/']).next().and_then(|x| x.parse().ok()).unwrap_or(200.0);
        let explicit = gain_field.split_once('(').and_then(|(_, b)| b.split(')').next()).and_then(|b| b.parse().ok());
        let baseline = explicit.or_else(|| f.get(4).and_then(|x| x.parse().ok())).unwrap_or(0);
        let initial = f.get(5).and_then(|x| x.parse().ok());
        let checksum = f.get(6).and_then(|x| x.parse::<i32>().ok()).map(|c| c as i16);
        channels.push(Channel { gain, baseline, name: f.get(8).unwrap_or(&"").to_string(), initial, checksum });
    }
    Ok((fs, samples, channels))
}

/// The MIT annotation code's symbol (`N`, `V`, `A`, …; `?` if unknown).
pub fn symbol(code: u8) -> char {
    // Index = code; codes 15 and 17 are unused.
    const S: &[u8] = b" NLRaVFJASEj/Q~?|?sT*D\"=pB^t+u?![]en@xf()r";
    S.get(code as usize).map_or('?', |&b| b as char)
}

/// Is the code a beat label (WFDB's `isqrs`)?
pub fn is_beat(code: u8) -> bool {
    matches!(code, 1..=13 | 25 | 30 | 34 | 35 | 38 | 41)
}

/// Decode format-212 bytes (two 12-bit two's-complement samples per three
/// bytes), interleaved over `nsig` channels.
pub fn decode_212(bytes: &[u8], nsig: usize) -> Vec<Vec<i32>> {
    let mut out = vec![Vec::new(); nsig];
    let mut k = 0usize;
    let sign = |v: i32| if v > 2047 { v - 4096 } else { v };
    for b in bytes.chunks_exact(3) {
        let s1 = (b[0] as i32) | ((b[1] as i32 & 0x0F) << 8);
        let s2 = (b[2] as i32) | ((b[1] as i32 & 0xF0) << 4);
        for s in [s1, s2] {
            out[k % nsig].push(sign(s));
            k += 1;
        }
    }
    out
}

/// Decode MIT-format annotations: `(sample, code)` for every beat label.
pub fn decode_annotations(bytes: &[u8]) -> Vec<(usize, u8)> {
    let mut out = Vec::new();
    let mut t = 0usize;
    let mut i = 0;
    while i + 1 < bytes.len() {
        let word = u16::from_le_bytes([bytes[i], bytes[i + 1]]);
        i += 2;
        let (code, value) = ((word >> 10) as u8, (word & 0x3FF) as usize);
        match code {
            0 if value == 0 => break,
            59 if i + 3 < bytes.len() => {
                // SKIP: a 32-bit interval follows (PDP-11 order: high word first).
                let hi = u16::from_le_bytes([bytes[i], bytes[i + 1]]) as u32;
                let lo = u16::from_le_bytes([bytes[i + 2], bytes[i + 3]]) as u32;
                t = (t as i64 + ((hi << 16 | lo) as i32) as i64) as usize;
                i += 4;
            }
            63 => i += value + (value & 1), // AUX string, padded to even length
            60..=62 => {}                   // NUM, SUB, CHN: no time step
            _ => {
                t += value;
                out.push((t, code));
            }
        }
    }
    out
}

impl Record {
    /// Read `<base>.hea`, `<base>.dat` and (if present) `<base>.atr`.
    pub fn open(base: &Path) -> Result<Record, WfdbError> {
        let with = |ext: &str| base.with_extension(ext);
        let (fs, samples, channels) = parse_header(&std::fs::read_to_string(with("hea"))?)?;
        let mut raw = decode_212(&std::fs::read(with("dat"))?, channels.len());
        for (c, (s, ch)) in raw.iter_mut().zip(&channels).enumerate() {
            s.truncate(samples);
            let check = |what, expected: i64, got: i64| {
                if expected == got {
                    Ok(())
                } else {
                    Err(WfdbError::Check { channel: c, what, expected, got })
                }
            };
            check("sample count", samples as i64, s.len() as i64)?;
            if let Some(v) = ch.initial {
                check("first value", v as i64, s.first().copied().unwrap_or(0) as i64)?;
            }
            if let Some(sum) = ch.checksum {
                let got = s.iter().fold(0i16, |a, &v| a.wrapping_add(v as i16));
                check("checksum", sum as i64, got as i64)?;
            }
        }
        let signals = raw
            .iter()
            .zip(&channels)
            .map(|(s, c)| s.iter().map(|&v| (v - c.baseline) as f64 / c.gain).collect())
            .collect();
        let annotations = std::fs::read(with("atr")).map(|b| decode_annotations(&b)).unwrap_or_default();
        Ok(Record { fs, channels, signals, annotations })
    }

    /// A window of `len` samples at `fs_out` Hz on channel `c`, with sample
    /// `at` (in the record's own rate) placed at index `r_at`, by linear
    /// interpolation. `None` if it runs off either end.
    pub fn window(&self, c: usize, at: usize, len: usize, r_at: usize, fs_out: f64) -> Option<Vec<f64>> {
        let s = self.signals.get(c)?;
        let step = self.fs / fs_out;
        (0..len)
            .map(|i| {
                let x = at as f64 + (i as f64 - r_at as f64) * step;
                let k = x.floor();
                if k < 0.0 || k as usize + 1 >= s.len() {
                    return None;
                }
                let (k, f) = (k as usize, x - k);
                Some(s[k] * (1.0 - f) + s[k + 1] * f)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_212_round_trips_signed_samples() {
        // Samples 5 and −3 (0xFFD) in one 3-byte group, one channel.
        let bytes = [0x05, 0xF0, 0xFD];
        assert_eq!(decode_212(&bytes, 1), vec![vec![5, -3]]);
    }

    #[test]
    fn annotations_accumulate_intervals_and_skip_aux() {
        let word = |code: u16, v: u16| (code << 10 | v).to_le_bytes();
        let mut b = Vec::new();
        b.extend(word(1, 100)); // N at 100
        b.extend(word(63, 2)); // AUX of 2 bytes
        b.extend([b'(', b'N']);
        b.extend(word(5, 50)); // V at 150
        b.extend([0, 0]);
        assert_eq!(decode_annotations(&b), vec![(100, 1), (150, 5)]);
    }

    #[test]
    fn header_reads_rate_and_gain() {
        let h = "100 2 360 650000\n100.dat 212 200 11 1024 995 -22131 0 MLII\n100.dat 212 200 11 1024 1011 20052 0 V5\n";
        let (fs, n, ch) = parse_header(h).unwrap();
        assert_eq!((fs, n, ch.len(), ch[0].gain, ch[0].baseline), (360.0, 650000, 2, 200.0, 1024));
        assert_eq!(ch[1].name, "V5");
        assert_eq!((ch[0].initial, ch[0].checksum), (Some(995), Some(-22131)));
    }

    #[test]
    fn symbols_and_beat_codes() {
        let s: String = [1, 2, 5, 6, 8, 12, 13, 14, 28, 34, 38, 41].iter().map(|&c| symbol(c)).collect();
        assert_eq!(s, "NLVFA/Q~+efr");
        assert!(is_beat(1) && is_beat(5) && is_beat(8) && !is_beat(14) && !is_beat(28));
    }
}
