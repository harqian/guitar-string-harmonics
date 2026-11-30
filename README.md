# guitar string harmonics

relative amplitudes of the first harmonics of plucked guitar strings (recorded in Audacity, project files `.aup3`), compared with the plucked-string model

    A_n  proportional to  |sin(n pi d / L)| / n^p        (p = 2 displacement, p = 1 force on the bridge, p = 0 acceleration)

d/L is the pluck position along the string, n the harmonic number. 453 plucks, 36 recordings, 6 string sets.

## what is here

| file | what it does |
|---|---|
| `aup3.py` | reads Audacity `.aup3` projects (sqlite, Audacity's binary tree format) into numpy |
| `pluck_lib.py` | pluck onset detection, ring check, Audacity-exact Plot Spectrum, harmonic table, noise detector |
| `run_all.py` | whole pipeline per recording: onsets, per-pluck spectra, harmonics, noise flags (`window_seconds fft_size out_dir`) |
| `model_fit.py` | fits p (and d/L) per pluck, error = rms dB over harmonics 2-10 |
| `harmonics_over_time_pdf.py` | one row per pluck: spectrogram, each harmonic over 8 s in dB, attack zoom (harmonics 1-8 in rainbow order) |
| `build_tables.py`, `build_sheets.py`, `build_big.py` | tables and Google Sheets (needs `GOG_ACCOUNT`) |
| `sanity/` | one-off checks (fret scaling, body response fit, peak-envelope fit, example plots) |
| `figures/` | figures and the per-pluck model fits as json |
| [release `per-pluck-pdfs-v1`](https://github.com/harqian/guitar-string-harmonics/releases/tag/per-pluck-pdfs-v1) | the six per-set pdfs (spectrogram, harmonics 1-8 over 8 s, attack zoom for every pluck) |
| `commit_and_push.sh` | commit and push this folder |

## how a pluck is found

1. envelope = max |sample| in 5 ms blocks
2. a pluck starts when the envelope goes above 25% of the track's loudest sample after having been below 8%
3. onset = first sample at or above 10% of that pluck's own peak, searched from 50 ms before to 100 ms after the crossing
4. kept if the string is still ringing (rms 0.3 to 1.3 s after the onset at least 15 dB above the quietest tenth of the track); an onset that is at least 50% of the track peak, rings 12 dB or more and has a spectral line 65 dB above the median bin is kept too

## how noise is flagged

spectrogram with 2048-sample Hann frames, hop 512. every frequency bin is compared with its own median over the 81 ms that ended 35 ms earlier. a frame is a burst when at least 30% of the bins in 300-5000 Hz or 300-16000 Hz are 6 dB or more above that reference at once. also flagged: another pluck or tap inside the window, and a window starting inside the previous pluck's window.

## findings so far (rms dB error over harmonics 2-10, clean plucks)

| window after onset | p=2 | p=1 | p fitted per pluck | median fitted p |
|---|---|---|---|---|
| 0.5 s (from +0.1 s) | 16.3 | 8.0 | 5.6 | 0.85 |
| +0.25 to +1.0 s | 14.8 | 8.1 | 5.9 | 1.00 |
| 3 s (from +0.1 s) | 11.9 | 9.0 | 6.4 | 1.30 |
| 6 s (from +0.1 s) | 11.1 | 9.4 | 6.0 | 1.35 |

- short windows follow the force-on-the-bridge law (p about 1); long windows average over decay (high harmonics decay faster), so p rises with window length
- the 2nd or 3rd harmonic is louder than the fundamental in about 40% of plucks, which a plucked string cannot do (force ratio cos(pi d/L) is below 1). not explained by the window, a wrong fundamental, or a fixed microphone and body response; the 2nd harmonic swings by up to 28 dB between consecutive plucks of the same string, so it comes from how each pluck is made
- the fundamental peaks 0.05 to 0.13 s after the onset; a fixed window after 0.1 s lands on the decay. using each harmonic's own peak in the first 0.35 s improves the fit by about 1 dB

## caveats

- spectra are Audacity's Plot Spectrum algorithm recomputed in python, not exports from Audacity (checked against 138 real exports, within 0.004 dB up to 60 dB below the peak)
- d/L is not measured for these recordings; 0.215 (an earlier sheet's value) times 2^(fret/12) on fretted tracks is an assumption
- the recordings and per-pluck spectra are not in this repository

## running

    uv run --with numpy --with scipy python3 run_all.py 3.0 131072 out     # recordings expected in raw/folder<N>/*.aup3
    uv run --with numpy python3 model_fit.py out
