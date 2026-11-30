"""pluck onset detection, audacity-exact spectrum, harmonic analysis and noise detection for the string recordings

onset, ring check, window and harmonic analysis reproduce the code claude.ai ran on 11/9-11/16
(recovered verbatim in prior_claude_tool_code.txt) so the 6 sets are comparable with the first two.
"""
import os
import numpy as np

WINDOW_START_AFTER_ONSET = float(os.environ.get("WINDOW_START", 0.1))
WINDOW_LENGTH = 3.0
FFT_SIZE = 131072


def detect_onsets(signal, sample_rate, high=0.25, low=0.08):
    """a pluck starts when the 5 ms max-abs envelope exceeds high * track peak after having been below low * track peak"""
    magnitude = np.abs(signal)
    track_peak = magnitude.max()
    frame = int(0.005 * sample_rate)
    frame_count = len(magnitude) // frame
    envelope = magnitude[:frame_count * frame].reshape(frame_count, frame).max(1)
    armed = True
    onsets = []
    for index, value in enumerate(envelope):
        if armed and value > high * track_peak:
            start = index * frame
            base = max(0, start - int(0.05 * sample_rate))
            segment = magnitude[base:start + int(0.1 * sample_rate)]
            local_peak = segment.max()
            onset_sample = base + int(np.argmax(segment >= 0.1 * local_peak))
            onsets.append((onset_sample, float(local_peak)))
            armed = False
        elif not armed and value < low * track_peak:
            armed = True
    return onsets, float(track_peak)


def ring_snr_db(signal, sample_rate, onset_seconds):
    """level of the string ringing 0.3 to 1.3 s after the onset against the quietest tenth of the track (0.5 s rms blocks)"""
    block = sample_rate // 2
    count = len(signal) // block
    block_rms = np.sqrt((signal[:count * block].astype(np.float64).reshape(count, block) ** 2).mean(1))
    noise_floor = np.percentile(block_rms, 10)
    start = int(onset_seconds * sample_rate + 0.3 * sample_rate)
    ringing = np.sqrt((signal[start:start + sample_rate].astype(np.float64) ** 2).mean())
    return float(20 * np.log10(ringing / noise_floor))


def tonality_db(signal, sample_rate, onset_seconds):
    """strongest spectral line against the median bin level in the 0.3-1.3 s after the onset. a string leaves sharp lines
    (68-71 dB on the plucks below), a tap or click leaves a smear (44-62 dB)"""
    start = int(onset_seconds * sample_rate + 0.3 * sample_rate)
    segment = signal[start:start + sample_rate].astype(np.float64)
    power = np.abs(np.fft.rfft(segment * np.hanning(len(segment)))) ** 2
    return float(10 * np.log10(power.max() / np.median(power)))


def find_plucks(signal, sample_rate, minimum_ring_db=15.0, recover_ring_db=12.0, recover_tonality_db=65.0, recover_peak_fraction=0.5):
    """old rule (11/9): keep an onset when the string is still ringing 0.3-1.3 s later, at least 15 dB above the track's quiet floor.
    added 11/27: an onset the 15 dB rule rejects is kept when it is loud (>= 50% of the track peak), rings at least 12 dB above
    the floor and is clearly tonal (>= 65 dB line-to-median). the old rule threw out real plucks that decay fast (ej12 octave tracks)."""
    onsets, track_peak = detect_onsets(signal, sample_rate)
    kept, rejected = [], []
    for onset_sample, local_peak in onsets:
        onset = onset_sample / sample_rate
        snr = ring_snr_db(signal, sample_rate, onset)
        tonal = tonality_db(signal, sample_rate, onset)
        entry = dict(onset=onset, peak=local_peak, ring_snr_db=snr, tonality_db=tonal, recovered=False)
        if snr >= minimum_ring_db:
            kept.append(entry)
        elif snr >= recover_ring_db and tonal >= recover_tonality_db and local_peak >= recover_peak_fraction * track_peak:
            entry["recovered"] = True
            kept.append(entry)
        else:
            rejected.append(entry)
    return kept, rejected, track_peak


def window_samples(onset_seconds, sample_rate, length=WINDOW_LENGTH):
    start = int(np.floor((onset_seconds + WINDOW_START_AFTER_ONSET) * sample_rate + 0.5))
    return start, start + int(length * sample_rate)


def audacity_spectrum(samples, fft_size=FFT_SIZE):
    """audacity 3.7.3 plot spectrum, algorithm spectrum, hann window: blocks of fft_size at half overlap, power averaged,
    0 dB for a full scale sine. returns level in dB for bins 1..fft_size/2-1 like the export button (dc and nyquist dropped)"""
    samples = np.asarray(samples, dtype=np.float64)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(fft_size) / fft_size)
    window_scale = 4.0 / window.sum() ** 2
    half = fft_size // 2
    total = np.zeros(half)
    blocks = 0
    start = 0
    while start + fft_size <= len(samples):
        spectrum = np.fft.rfft(window * samples[start:start + fft_size])
        total += (spectrum.real ** 2 + spectrum.imag ** 2)[:half]
        start += half
        blocks += 1
    level = 10 * np.log10(total * window_scale / blocks)
    return level[1:half]


def padded_spectrum(samples, fft_size):
    """for windows shorter than fft_size (attack windows, 0.1-0.15 s): hann over the clip itself, zero padded to fft_size, same level scale and bins as audacity_spectrum"""
    samples = np.asarray(samples, dtype=np.float64)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(len(samples)) / len(samples))
    spectrum = np.fft.rfft(window * samples, n=fft_size)
    level = 10 * np.log10((spectrum.real ** 2 + spectrum.imag ** 2)[:fft_size // 2] * 4.0 / window.sum() ** 2)
    return level[1:]


def frequencies(sample_rate, fft_size=FFT_SIZE):
    return np.arange(1, fft_size // 2) * sample_rate / fft_size


NOTE_NAMES = [f"{name}{octave}" for octave in range(0, 8) for name in "C C# D D# E F F# G G# A A# B".split()]
NOTE_FREQUENCIES = {name: 440 * 2 ** ((index - 57) / 12) for index, name in enumerate(NOTE_NAMES)}


def nearest_note(frequency):
    name = min(NOTE_FREQUENCIES, key=lambda candidate: abs(np.log2(frequency / NOTE_FREQUENCIES[candidate])))
    return name, 1200 * np.log2(frequency / NOTE_FREQUENCIES[name])


def _peak(frequency, level, low, high):
    mask = (frequency >= low) & (frequency <= high)
    index = int(np.argmax(level[mask]))
    return frequency[mask][index], level[mask][index]


def estimate_fundamental(frequency, level):
    """harmonic sum over candidate fundamentals 70-700 Hz: power of the loudest bin within 3% of k*f for k=1..6"""
    power = 10 ** (level / 10)
    best_frequency, best_sum = None, None
    for candidate in np.arange(70, 700, 0.5):
        total = 0.0
        for k in range(1, 7):
            mask = (frequency >= k * candidate * 0.97) & (frequency <= k * candidate * 1.03)
            total += power[mask].max()
        if best_sum is None or total > best_sum:
            best_frequency, best_sum = candidate, total
    return best_frequency


def analyse_harmonics(frequency, level, fundamental_guess, harmonic_count=10, tolerance=0.06):
    """the sheet's method: fundamental = loudest bin within 6% of the guess; harmonic n = loudest bin within 6% of n*f0
    (never wider than f0/2 so it cannot reach the neighbouring harmonic); relative amplitude = 10^(dB below fundamental / 20);
    B = ((measured / (n*f0))^2 - 1) / n^2"""
    f0, f0_level = _peak(frequency, level, fundamental_guess * (1 - tolerance), fundamental_guess * (1 + tolerance))
    rows = []
    for n in range(1, harmonic_count + 1):
        expected = n * f0
        half_width = min(tolerance * expected, 0.5 * f0)
        measured, harmonic_level = _peak(frequency, level, expected - half_width, expected + half_width)
        rows.append(dict(n=n, expected_hz=expected, measured_hz=float(measured), deviation_hz=float(measured - expected),
                         level_db=float(harmonic_level), db_below_fundamental=float(harmonic_level - f0_level),
                         relative_amplitude=float(10 ** ((harmonic_level - f0_level) / 20)),
                         inharmonicity_b=float(((measured / expected) ** 2 - 1) / n ** 2)))
    return float(f0), float(f0_level), rows


# ---- noise detection -------------------------------------------------------------------------------------------

NOISE_FRAME = 2048          # 46 ms hann frames
NOISE_HOP = 512             # 11.6 ms
NOISE_BANDS_HZ = {"string band 300-5000 Hz": (300.0, 5000.0), "full band 300-16000 Hz": (300.0, 16000.0)}
NOISE_REFERENCE_FIRST_BACK = 9   # reference = per-bin median of frames t-9 .. t-3 (81 ms that ends 35 ms before the frame)
NOISE_REFERENCE_LAST_BACK = 3
NOISE_RISE_DB = 6.0         # a bin counts as risen when it is this far above its own reference
NOISE_BIN_FRACTION = 0.30   # a frame is a burst when this fraction of a band's bins have risen at once


def noise_bursts(window_samples, sample_rate):
    """burst detector for one analysis window.

    a ringing string only decays: each partial is a narrow line that falls smoothly. a tap, scrape or handling click instead
    lifts most frequencies at the same moment. so: hann spectrogram (2048 samples, hop 512). for every frame, every frequency
    bin is compared with its own median over the 81 ms that ended 35 ms earlier. a frame is a burst when at least 30% of the
    bins in a band are 6 dB or more above that reference at once, in the string band (300-5000 Hz) or the full band
    (300-16000 Hz). at chance a bin passes that test about 6% of the time, so 30% is far outside the normal noise-floor wobble.
    the first 9 frames (about 0.1 s of the window) have no reference and are not checked."""
    samples = np.asarray(window_samples, dtype=np.float64)
    window = np.hanning(NOISE_FRAME + 1)[:-1]
    frame_count = 1 + (len(samples) - NOISE_FRAME) // NOISE_HOP
    index = np.arange(NOISE_FRAME)[None, :] + NOISE_HOP * np.arange(frame_count)[:, None]
    spectrum = np.fft.rfft(samples[index] * window, axis=1)
    power_db = 10 * np.log10(spectrum.real ** 2 + spectrum.imag ** 2 + 1e-20)
    bin_frequency = np.fft.rfftfreq(NOISE_FRAME, 1 / sample_rate)
    fractions = {}
    median_rises = {}
    for band_name, (low, high) in NOISE_BANDS_HZ.items():
        band_db = power_db[:, (bin_frequency >= low) & (bin_frequency <= high)]
        fraction = np.zeros(frame_count)
        median_rise = np.zeros(frame_count)
        for frame in range(NOISE_REFERENCE_FIRST_BACK, frame_count):
            reference = np.median(band_db[frame - NOISE_REFERENCE_FIRST_BACK:frame - NOISE_REFERENCE_LAST_BACK + 1], axis=0)
            rise = band_db[frame] - reference
            fraction[frame] = (rise >= NOISE_RISE_DB).mean()
            median_rise[frame] = np.median(rise)
        fractions[band_name] = fraction
        median_rises[band_name] = median_rise
    widest = np.max([fractions[name] for name in NOISE_BANDS_HZ], axis=0)
    strongest = np.max([median_rises[name] for name in NOISE_BANDS_HZ], axis=0)
    burst_frames = widest >= NOISE_BIN_FRACTION
    events = []
    frame = 0
    while frame < frame_count:
        if burst_frames[frame]:
            end = frame
            while end + 1 < frame_count and burst_frames[end + 1]:
                end += 1
            peak_frame = frame + int(np.argmax(widest[frame:end + 1]))
            events.append(dict(time=(peak_frame * NOISE_HOP + NOISE_FRAME / 2) / sample_rate,
                               median_rise_db=float(strongest[peak_frame]), bin_fraction=float(widest[peak_frame]),
                               frames=end - frame + 1))
            frame = end + 1
        else:
            frame += 1
    return events, widest, strongest
