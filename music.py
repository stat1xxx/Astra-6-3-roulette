"""Original synthesized score for the ASTRA 6.3 roulette clip (17.3 s, 120 BPM, A minor)."""
import numpy as np, wave
from scipy.signal import butter, sosfilt

SR = 44100
DUR = 17.3
N = int(SR * DUR)
T_LAUNCH, T_LOCK, T_DROP, T_LAND, T_FREEZE = 1.2, 5.0, 11.0, 13.3, 14.3
BEAT = 0.5
rng = np.random.default_rng(5)

L = np.zeros(N); R = np.zeros(N)

def add(sig, t0, gain=1.0, pan=0.0):
    i = int(t0 * SR)
    if i >= N: return
    sig = sig[:N - i]
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    L[i:i + len(sig)] += sig * gain * l * 1.414
    R[i:i + len(sig)] += sig * gain * r * 1.414

def env(n, a=0.005, d=0.3):
    t = np.arange(n) / SR
    return np.minimum(1, t / a) * np.exp(-t / d)

def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x)
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], 'band', fs=SR, output='sos'), x)

def kick():
    n = int(0.45 * SR); t = np.arange(n) / SR
    f = 45 + 95 * np.exp(-t / 0.04)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * env(n, 0.001, 0.22) + 0.3 * hp(rng.standard_normal(n), 2000) * env(n, 0.0005, 0.006)

def hat(open_=False):
    n = int((0.18 if open_ else 0.06) * SR)
    return hp(rng.standard_normal(n), 7000) * env(n, 0.0005, 0.06 if open_ else 0.015)

def clap():
    n = int(0.25 * SR)
    x = bp(rng.standard_normal(n), 900, 4000)
    e = np.zeros(n)
    for k in range(3): e += env(n, 0.001, 0.012) * 0 + np.r_[np.zeros(int(k * 0.011 * SR)), env(n - int(k * 0.011 * SR), 0.001, 0.02 if k < 2 else 0.12)]
    return x * e

def saw(freq, n, det=0.0):
    t = np.arange(n) / SR
    out = np.zeros(n)
    for h in range(1, 14):
        out += np.sin(2 * np.pi * freq * (1 + det) * h * t) / h
    return out

def note_f(m): return 440 * 2 ** ((m - 69) / 12)

def bass_note(m, dur):
    n = int(dur * SR)
    x = saw(note_f(m), n) + 0.5 * np.sin(2 * np.pi * note_f(m - 12) * np.arange(n) / SR)
    return lp(x, 380) * env(n, 0.004, dur * 0.6)

def pad(chord, dur, att=0.6):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.zeros(n)
    for m in chord:
        for d in (-0.004, 0.0, 0.005):
            x += saw(note_f(m), n, d)
    x = lp(x, 1400)
    e = np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.4).clip(0, 1)
    return x * e / (len(chord) * 3)

def boom(dur=2.5):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 32 + 60 * np.exp(-t / 0.15)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.002, 0.9)
    x += lp(rng.standard_normal(n), 900) * env(n, 0.001, 0.35) * 0.6
    x += hp(rng.standard_normal(n), 3000) * env(n, 0.001, 0.08) * 0.3
    return x

def riser(dur):
    n = int(dur * SR); t = np.arange(n) / SR; k = t / dur
    x = rng.standard_normal(n)
    out = np.zeros(n); blk = 2048
    for i in range(0, n, blk):
        fc = 300 + 7000 * k[i] ** 2
        out[i:i + blk] = bp(x[i:i + blk + 0], fc * 0.7, min(fc * 1.3, 20000))[:len(out[i:i + blk])]
    tone = np.sin(2 * np.pi * np.cumsum(220 + 660 * k ** 2) / SR) * 0.25
    return (out * 0.6 + tone) * k ** 1.6

def tick():
    n = int(0.03 * SR)
    return bp(rng.standard_normal(n), 2500, 9000) * env(n, 0.0003, 0.005)

# ---- chords: Am F C G (MIDI) ----
CH = [[57, 60, 64], [53, 57, 60], [48, 52, 55, 60], [55, 59, 62]]
BASS = [45, 41, 48, 43]

# pad bed through the whole clip (2 s per chord)
t = 0.0; i = 0
while t < DUR:
    add(pad(CH[i % 4], 2.0 + 0.4, att=0.5), t, 0.45, 0)
    t += 2.0; i += 1

# intro pulse (0..lock): ticking hats + soft bass
for b in np.arange(0, T_LOCK, BEAT / 2):
    if b >= T_LAUNCH or int(b / (BEAT / 2)) % 2 == 0:
        add(hat(), b, 0.3 if b < T_LAUNCH else 0.45, 0.3)
for b in np.arange(T_LAUNCH, T_LOCK, BEAT):
    k = int(b / 2.0) % 4
    add(bass_note(BASS[k], BEAT * 0.9), b + BEAT / 2, 0.6)
add(riser(T_LOCK - 2.6), 2.6, 0.45)

# lock hit + main groove (lock .. drop)
add(boom(2.0), T_LOCK, 0.9)
for b in np.arange(T_LOCK, T_DROP, BEAT):
    add(kick(), b, 0.95)
    add(hat(), b + BEAT / 2, 0.35, 0.35)
    add(hat(), b + BEAT / 4, 0.16, -0.35)
    if int(round((b - T_LOCK) / BEAT)) % 2 == 1: add(clap(), b, 0.45)
    k = int(b / 2.0) % 4
    add(bass_note(BASS[k], BEAT * 0.45), b + BEAT / 2, 0.6)
    add(bass_note(BASS[k] + 12, BEAT * 0.2), b + BEAT * 0.75, 0.25)
for b in np.arange(T_DROP - 1.0, T_DROP, BEAT / 4):     # fill
    add(hat(), b, 0.3, 0.2)

# drop: groove out, riser + ball clicks
add(riser(T_LAND - T_DROP), T_DROP, 0.6)
add(boom(1.0), T_DROP, 0.35)
ts = T_DROP + 0.05; gap = 0.06
while ts < T_LAND - 0.05:
    add(tick(), ts, 0.55 * (1 - (ts - T_DROP) / (T_LAND - T_DROP)) + 0.15, rng.uniform(-0.4, 0.4))
    ts += gap; gap *= 1.12

# land hit, short groove, then freeze impact and tail
add(boom(2.2), T_LAND, 1.0)
for b in np.arange(T_LAND, T_FREEZE, BEAT / 2):
    add(kick(), b, 0.8) if int(round((b - T_LAND) / (BEAT / 2))) % 2 == 0 else add(hat(True), b, 0.3)
add(boom(3.0), T_FREEZE, 1.0)
add(pad([57, 60, 64, 69], DUR - T_FREEZE + 0.1, att=0.05), T_FREEZE, 0.45)

# subtle room ambience from the source is mixed in by ffmpeg later
mix = np.stack([L, R], 1)
mix = lp(mix.T, 16000).T
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.6) / np.tanh(1.6) * 0.89
fade = np.ones(N); fl = int(1.2 * SR); fade[-fl:] = np.linspace(1, 0, fl) ** 1.5
mix *= fade[:, None]
pcm = (mix * 32767).astype(np.int16)
with wave.open('music.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
print('ok', DUR)
