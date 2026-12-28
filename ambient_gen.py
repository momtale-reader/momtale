#!/usr/bin/env python3
"""Synthesize long, slowly-evolving natural ambience beds (mono 32 kHz).

Four beds: rain, night (crickets), wind, sea. Each is 12 minutes, built from
independent slow random-walk gain curves over fixed filter bands, so the
texture never repeats on any cycle the ear can lock onto.
"""
import sys, os, subprocess
import numpy as np
from scipy import signal

SR = 32000
DUR = 720.0
N = int(SR * DUR)
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/amb"
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(20261228)


def white(n):
    return rng.standard_normal(n).astype(np.float32)


def filt(x, kind, f, order=2, q=1.0):
    if kind == "lp":
        sos = signal.butter(order, f / (SR / 2), "low", output="sos")
    elif kind == "hp":
        sos = signal.butter(order, f / (SR / 2), "high", output="sos")
    elif kind == "bp":
        lo, hi = f
        sos = signal.butter(order, [lo / (SR / 2), hi / (SR / 2)], "band", output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def brown(n):
    x = np.cumsum(white(n), dtype=np.float32)
    x -= np.linspace(x[0], x[-1], n, dtype=np.float32)
    return filt(x, "hp", 25.0, 2)


def slow_walk(n, rate_hz, lo=0.0, hi=1.0, seed_scale=1.0):
    """Smooth random walk in [lo,hi] with roughly `rate_hz` characteristic speed."""
    k = max(8, int(SR * 0.05))                      # 50 ms control grid
    m = n // k + 3
    w = rng.standard_normal(m).astype(np.float32) * seed_scale
    # cumulative random walk, then smooth
    walk = np.cumsum(w)
    walk -= walk.min()
    if walk.max() > 0:
        walk /= walk.max()
    walk = walk * (hi - lo) + lo
    ctrl = np.interp(np.arange(n) / k, np.arange(m), walk).astype(np.float32)
    # smooth to the requested rate
    fc = max(0.01, min(2.0, rate_hz * 4))
    sos = signal.butter(2, fc / (SR / 2), "low", output="sos")
    sm = signal.sosfiltfilt(sos, ctrl).astype(np.float32)
    sm -= sm.min()
    if sm.max() > 0:
        sm /= sm.max()
    return (sm * (hi - lo) + lo).astype(np.float32)


def norm_rms(x, target_db):
    r = float(np.sqrt(np.mean(x * x)) + 1e-12)
    g = 10 ** (target_db / 20.0) / r
    return (x * g).astype(np.float32)


def soft_limit(x, ceiling=0.89):
    return (np.tanh(x / ceiling) * ceiling).astype(np.float32)


def write_wav(path, x):
    import wave
    x = np.clip(x, -1, 1)
    pcm = (x * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def drops(n, density_per_s, amp_lo, amp_hi, fc_lo, fc_hi):
    """Sparse short water-drop transients."""
    out = np.zeros(n, dtype=np.float32)
    count = int(density_per_s * n / SR)
    pos = rng.integers(0, n - 2000, count)
    for p in pos:
        dur = int(rng.integers(120, 900))
        f = rng.uniform(fc_lo, fc_hi)
        t = np.arange(dur) / SR
        env = np.exp(-t * rng.uniform(60, 220)).astype(np.float32)
        tone = np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)).astype(np.float32)
        burst = tone * env * rng.uniform(amp_lo, amp_hi)
        out[p:p + dur] += burst
    return out


# ---------------------------------------------------------------- rain
def gen_rain():
    print("rain ...", flush=True)
    x = np.zeros(N, dtype=np.float32)
    rumble = filt(brown(N), "lp", 220, 2)
    body = filt(white(N), "bp", (280, 2600), 2)
    hiss = filt(white(N), "bp", (2200, 11000), 2)
    drop = drops(N, 26, 0.0015, 0.012, 900, 5200)
    drop = filt(drop, "bp", (700, 7000), 2)

    surge = slow_walk(N, 0.02, 0.70, 1.0)
    g_r = slow_walk(N, 0.03, 0.35, 1.0)
    g_b = slow_walk(N, 0.07, 0.55, 1.0)
    g_h = slow_walk(N, 0.11, 0.45, 1.0)
    g_d = slow_walk(N, 0.05, 0.15, 1.0)

    x += norm_rms(rumble, -30) * g_r
    x += norm_rms(body, -22) * g_b * surge
    x += norm_rms(hiss, -26) * g_h * surge
    x += norm_rms(drop, -34) * g_d
    return x


# ---------------------------------------------------------------- wind
def gen_wind():
    print("wind ...", flush=True)
    x = np.zeros(N, dtype=np.float32)
    gust = slow_walk(N, 0.055, 0.0, 1.0)
    gust = (gust ** 1.6).astype(np.float32)
    # occasional stronger gusts
    swell = slow_walk(N, 0.02, 0.75, 1.0)
    gust = np.clip(gust * swell * 1.25, 0, 1).astype(np.float32)

    low = filt(brown(N), "lp", 180, 2)
    mid = filt(white(N), "bp", (190, 950), 2)
    leaf = filt(white(N), "bp", (1100, 5200), 2)
    air = filt(white(N), "bp", (600, 3000), 2)

    flick = slow_walk(N, 0.4, 0.4, 1.0)
    x += norm_rms(low, -26) * (0.55 + 0.45 * gust)
    x += norm_rms(mid, -24) * gust
    x += norm_rms(leaf, -32) * (gust ** 2.0) * flick
    x += norm_rms(air, -34) * (0.3 + 0.7 * gust)
    return x


# ---------------------------------------------------------------- sea
def gen_sea():
    print("sea ...", flush=True)
    x = np.zeros(N, dtype=np.float32)
    t = np.arange(N, dtype=np.float32) / SR
    base = 2.0 * (slow_walk(N, 0.035, 0.0, 1.0) - 0.5)      # dominant, irregular
    for f, a, ph in [(0.0531, 0.34, 0.7), (0.0317, 0.26, 2.3), (0.0871, 0.17, 5.1)]:
        base += a * np.sin(2 * np.pi * f * t + ph).astype(np.float32)
    swell = (0.5 + 0.5 * np.tanh(base * 1.15)).astype(np.float32)

    low = filt(white(N), "lp", 420, 2)
    wash = filt(white(N), "bp", (300, 1800), 2)
    foam = filt(white(N), "bp", (1200, 7000), 2)
    deep = filt(brown(N), "lp", 120, 2)

    x += norm_rms(deep, -29) * (0.4 + 0.6 * swell)
    x += norm_rms(low, -24) * swell
    x += norm_rms(wash, -26) * (swell ** 1.4)
    x += norm_rms(foam, -32) * (swell ** 3.0)
    return x


# ---------------------------------------------------------------- night
def gen_night():
    print("night ...", flush=True)
    x = np.zeros(N, dtype=np.float32)
    t = np.arange(N, dtype=np.float32) / SR

    bed = filt(white(N), "lp", 700, 2)
    air = filt(white(N), "bp", (1500, 8000), 2)
    x += norm_rms(bed, -43) * slow_walk(N, 0.03, 0.5, 1.0)
    x += norm_rms(air, -47) * slow_walk(N, 0.05, 0.4, 1.0)

    def chirp_voice(freq, rate, pulserate, level, seed):
        r = np.random.default_rng(seed)
        voice = np.zeros(N, dtype=np.float32)
        pos = r.uniform(0, 0.5)
        while pos < DUR - 0.3:
            pulses = int(r.integers(3, 7))
            pd = 1.0 / pulserate
            amp = level * r.uniform(0.55, 1.15)
            for k in range(pulses):
                start = int((pos + k * pd) * SR)
                plen = int(pd * r.uniform(0.5, 0.68) * SR)
                if start + plen >= N:
                    break
                tt = np.arange(plen) / SR
                env = np.sin(np.pi * tt / (plen / SR)) ** 1.6
                f0 = freq * (1 + 0.006 * r.standard_normal())
                tone = np.sin(2 * np.pi * f0 * tt + r.uniform(0, 6.28)).astype(np.float32)
                voice[start:start + plen] += (tone * env * amp).astype(np.float32)
            gap = (1.0 / rate) * float(np.exp(r.normal(0, 0.22)))
            if r.random() < 0.12:
                gap += r.uniform(1.5, 6.0)
            pos += gap
        return voice

    voices = [
        (2680, 0.80, 24, 0.10, 21),
        (3120, 1.06, 29, 0.12, 22),
        (3760, 0.92, 27, 0.14, 23),
        (4320, 1.14, 31, 0.16, 24),
        (4820, 0.74, 23, 0.10, 25),
        (5240, 1.30, 34, 0.07, 26),
    ]
    for f, rate, pr, lvl, sd in voices:
        v = chirp_voice(f, rate, pr, lvl, sd)
        v = filt(v, "bp", (f * 0.8, min(f * 1.25, 9000)), 2)
        env = slow_walk(N, rng.uniform(0.006, 0.022), 0.0, 1.0)
        x += v * env
    return x


LAYERS = [("rain", gen_rain), ("wind", gen_wind), ("sea", gen_sea), ("night", gen_night)]

for name, fn in LAYERS:
    x = fn()
    x = filt(x, "hp", 28, 2)                     # remove DC / sub rumble
    x = norm_rms(x, -25.5)
    x = soft_limit(x, 0.92)
    x = norm_rms(x, -25.5)
    wav = os.path.join(OUT, name + ".wav")
    write_wav(wav, x)
    mp3 = os.path.join(OUT, name + ".mp3")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav,
                    "-c:a", "libmp3lame", "-b:a", "80k", "-ar", str(SR), "-ac", "1", mp3], check=True)
    # stats
    seg = x[: SR * 60]
    freqs, psd = signal.welch(seg, SR, nperseg=8192)
    centroid = float((freqs * psd).sum() / psd.sum())
    # modulation spectrum of the envelope 20-1000 Hz band
    env = np.abs(signal.hilbert(x[: SR * 60]))[::32]
    modf, modp = signal.welch(env - env.mean(), SR / 32, nperseg=min(4096, len(env)))
    peak_mod = float(modf[np.argmax(modp[1:]) + 1])
    print(f"{name:6s} rms={20*np.log10(np.sqrt((x*x).mean())):.1f} dBFS "
          f"peak={20*np.log10(np.abs(x).max()):.1f} centroid={centroid:.0f} Hz "
          f"mod_peak={peak_mod:.1f} Hz size={os.path.getsize(mp3)/1e6:.1f} MB", flush=True)
    del x
print("done")
