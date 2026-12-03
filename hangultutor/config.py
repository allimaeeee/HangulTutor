from dataclasses import dataclass, field


@dataclass
class Config:
    """All tunable numbers live here. Defaults are UNCALIBRATED starting points:
    tune them against real learner/native recordings (see ARCHITECTURE.md)."""

    sample_rate: int = 16000
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    n_mels: int = 40
    n_mfcc: int = 12
    lpc_order: int = 14
    formant_backend: str = "auto"        # "auto" = Praat (parselmouth) if installed, else built-in LPC; or "lpc" / "praat"
    praat_ceilings: tuple = (4800.0, 5500.0, 6200.0)   # max-formant candidates; the steadiest track wins

    # pass margins
    pass_threshold: float = 0.30          # token/word similarity needed to pass
    weakest_token_factor: float = 0.75    # every token must reach threshold * factor
    critical_metric_floor: float = 0.30   # formant/VOT/centroid below this fails the token outright

    # scoring scales (smaller = stricter)
    mfcc_tau: float = 100.0                # MFCC (dB-domain) distance at which score = e^-1
    formant_bark_tau: float = 1.6         # Bark distance (F1,F2) at which score = e^-1
    centroid_oct_tau: float = 0.4         # octaves of spectral-centroid error -> e^-1
    vot_tau_ms: float = 35.0
    f0_tau_semitones: float = 2.5         # difference in vowel-onset pitch shift -> e^-1
    duration_log_tau: float = 0.6         # |ln(ratio)| -> e^-1

    # segmentation
    word_gap_ms: float = 250.0            # silence gap that splits words when no "next" clicks
    click_end_pad_ms: float = 100.0       # speech may trail the "next" click slightly

    # locating the attempt inside an item ("hmm... I don't know..." before/after the real attempt)
    attempt_ratio: tuple = (0.5, 2.0)     # a candidate's length must be within this range of the reference's length
    attempt_margin: float = 0.03          # a sub-window must beat the whole item by this much to be chosen
    attempt_max_candidates: int = 8
    no_attempt_score: float = 0.50        # several speech chunks and the best scores below this: "no attempt heard" (uncalibrated)

    # component weights per token class (renormalised over available metrics)
    weights: dict = field(default_factory=lambda: {
        "vowel":     {"formant": 0.60, "spectral": 0.15, "envelope": 0.10, "duration": 0.15},
        "sonorant":  {"formant": 0.35, "spectral": 0.30, "voiced": 0.20, "envelope": 0.10, "duration": 0.20},
        "stop":      {"spectral": 0.15, "centroid": 0.25, "vot": 0.25, "f0": 0.15, "envelope": 0.05, "duration": 0.15},
        "fricative": {"spectral": 0.35, "centroid": 0.35, "envelope": 0.10, "duration": 0.20},
    })
