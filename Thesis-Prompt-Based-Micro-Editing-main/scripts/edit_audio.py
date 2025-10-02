import os
import numpy as np
from pathlib import Path
from pydub import AudioSegment
import torchaudio
from scipy.signal import butter, lfilter
import librosa

# -- Format conversions --

def mp3_to_wav(src: Path, dst: Path = None) -> Path:
    dst = Path(dst or src.with_suffix('.wav'))
    wav, sr = torchaudio.load(str(src))
    torchaudio.save(str(dst), wav, sr)
    return dst


def wav_to_mp3(src: Path, dst: Path):
    AudioSegment.from_wav(str(src)).export(str(dst), format='mp3')


# -- Time parsing --

def parse_time(ts: str) -> int:
    h, m, s = ts.split(':'); s, ms = s.split(',')
    return (int(h)*3600 + int(m)*60 + int(s)) * 1000 + int(ms)


# -- Segment cutting --

def cut_audio(src: Path, edits: list[dict], dest: Path):
    audio = AudioSegment.from_file(str(src))
    dest.mkdir(parents=True, exist_ok=True)
    for i, e in enumerate(edits, 1):
        clip = audio[parse_time(e['start_time']):parse_time(e['end_time'])]
        clip.export(str(dest/f'clip_{i}.wav'), format='wav')


# -- Core blending --

def paste_audio_segments(orig: Path, edits: list[dict], clips: Path, out: Path, blend=True):
    orig_audio = AudioSegment.from_file(str(orig))
    edits = sorted(edits, key=lambda e: parse_time(e['start_time']))
    result, pos, prev_tts = AudioSegment.empty(), 0, False

    for i, e in enumerate(edits, 1):
        start, end = parse_time(e['start_time']), parse_time(e['end_time'])
        if start > pos:
            seg = orig_audio[pos:start]
            if prev_tts and len(seg) > 0:  # Only fade if segment is non-empty
                seg = seg.fade_in(min(150, len(seg)))
            result += seg
            prev_tts = False

        clip_path = clips / f'edited_{i}.wav'
        if not clip_path.exists():
            result += orig_audio[start:end]
            prev_tts = False
        else:
            tts = AudioSegment.from_file(str(clip_path))
            if blend:
                tts = _blend(tts, orig_audio, start, end)
            result += tts
            prev_tts = True
        pos = end

    tail = orig_audio[pos:]
    if prev_tts and len(tail) > 0:  # Only fade if tail is non-empty
        tail = tail.fade_in(min(150, len(tail)))
    result += tail

    out.parent.mkdir(parents=True, exist_ok=True)
    result.export(str(out), format='wav')

# -- Blending operations --

def _blend(tts: AudioSegment, orig: AudioSegment, s: int, e: int) -> AudioSegment:
    ctx = orig[max(0,s-500):min(len(orig), e+500)]
    tts = tts.apply_gain(_gain_db(_active_rms(ctx), _active_rms(tts)))

    noise = _extract_noise(orig, s, e)
    if noise:
        bed = (noise * int(np.ceil(len(tts)/len(noise))))[:len(tts)]
        tts = tts.overlay(bed.apply_gain(-20))

    tts = tts.fade_in(min(150,len(tts)//10)).fade_out(min(150,len(tts)//10))

    voice = _find_voice(orig, s, e)
    if voice: tts = _match_eq(tts, voice)
    return tts


# -- Utilities --

def _active_rms(seg: AudioSegment, thresh_db=-40) -> float:
    rms_vals = [c.rms for c in (seg[i:i+100] for i in range(0,len(seg),100)) if c.dBFS>thresh_db]
    return float(np.percentile(rms_vals,75)) if rms_vals else max(seg.rms,1)


def _gain_db(orig_rms: float, tts_rms: float) -> float:
    return 20*np.log10(orig_rms/tts_rms) if orig_rms and tts_rms else 0


def _extract_noise(audio: AudioSegment, s: int, e: int, w=300) -> AudioSegment | None:
    zones = [audio[max(0,s-2000):s], audio[e:e+2000]]
    chunks = [z[i:i+w] for z in zones for i in range(0,len(z)-w,w//2)]
    quiet = [c for c in chunks if c.rms>0]
    return min(quiet, key=lambda c:c.rms) if quiet else None


def _find_voice(audio: AudioSegment, s: int, e: int, r=5000) -> AudioSegment | None:
    seg = audio[max(0,s-r):e+r]
    cand = (seg[i:i+500] for i in range(0,len(seg),500))
    best = max(cand, key=lambda c:c.rms if c.rms>0 else 0)
    return best if best.dBFS>-25 else None


def _match_eq(src: AudioSegment, tgt: AudioSegment) -> AudioSegment:
    # Directly convert and normalize arrays
    sf = np.array(src.get_array_of_samples(), np.float32) / 32767.0
    tf = np.array(tgt.get_array_of_samples(), np.float32) / 32767.0

    sc = librosa.feature.spectral_centroid(y=sf, sr=src.frame_rate).mean()
    tc = librosa.feature.spectral_centroid(y=tf, sr=tgt.frame_rate).mean()
    ratio = tc/sc if sc else 1

    filter_type = 'low' if ratio<0.8 else 'high' if ratio>1.2 else None
    if filter_type:
        cutoff = ratio if filter_type=='low' else 0.7
        b,a = butter(2, cutoff, btype=filter_type)
        sig = lfilter(b, a, sf)
        data = np.int16(sig*32767)
        return AudioSegment(data.tobytes(), frame_rate=src.frame_rate,
                            sample_width=src.sample_width, channels=src.channels)
    return src