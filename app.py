import io
import math
import os
import re
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st
from pydub import AudioSegment
from pydub.effects import normalize
from pydub.silence import split_on_silence
from scipy.io import wavfile

try:
    from gtts import gTTS
    HAS_GTTS = True
except Exception:
    HAS_GTTS = False

try:
    import speech_recognition as sr
    HAS_SR = True
except Exception:
    HAS_SR = False

try:
    import whisper
    HAS_WHISPER = True
except Exception:
    HAS_WHISPER = False

st.set_page_config(
    page_title="Fluentra AI — Your Personal Speech Coach",
    page_icon="🤖",
    layout="wide",
)

# ---------- Polished Dark Futuristic UI ----------
st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  }
  h1, h2, h3, .brand-font, .score-number {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
  }
  .stApp {
    background:
      radial-gradient(ellipse 70% 50% at 15% 0%, rgba(59, 130, 246, 0.16), transparent 60%),
      radial-gradient(ellipse 65% 50% at 85% 5%, rgba(99, 102, 241, 0.14), transparent 60%),
      #030712;
  }
  .hero-wrap {
    text-align: center;
    padding: 0.4rem 0 0.8rem 0;
  }
  .header-title {
    font-family: 'Space Grotesk', sans-serif;
    color: #f8fafc;
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0.1rem 0;
  }
  .header-accent {
    background: linear-gradient(90deg, #60a5fa, #38bdf8, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .subtitle {
    color: #94a3b8;
    font-size: 0.95rem;
    margin-bottom: 0.4rem;
  }
  .teacher-message {
    background: linear-gradient(135deg, rgba(30, 58, 138, 0.45) 0%, rgba(15, 23, 42, 0.92) 70%);
    color: #e2e8f0;
    border-radius: 16px;
    padding: 16px 18px;
    margin: 8px 0 12px 0;
    font-size: 0.95rem;
    line-height: 1.6;
    box-shadow: 0 8px 28px rgba(37, 99, 235, 0.18);
    border: 1px solid rgba(96, 165, 250, 0.35);
  }
  .score-card {
    background: rgba(15, 23, 42, 0.88);
    border-radius: 14px;
    padding: 14px 10px;
    text-align: center;
    box-shadow: 0 4px 18px rgba(2, 6, 23, 0.65);
    border: 1px solid rgba(59, 130, 246, 0.35);
  }
  .score-number {
    font-size: 1.7rem;
    font-weight: 700;
    color: #60a5fa;
    line-height: 1.15;
  }
  .score-label {
    font-size: 0.76rem;
    color: #94a3b8;
    margin-top: 4px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .filler-pill {
    background: rgba(245, 158, 11, 0.2);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.45);
    padding: 1px 6px;
    border-radius: 6px;
    font-weight: 600;
  }
</style>
""",
    unsafe_allow_html=True,
)

ROBOT_SVG = """
<svg width="52" height="52" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
 <defs>
  <linearGradient id="bodyGrad" x1="0" x2="1" y1="0" y2="1">
   <stop offset="0%" stop-color="#4f46e5"/>
   <stop offset="100%" stop-color="#0f172a"/>
  </linearGradient>
 </defs>
 <rect x="18" y="28" rx="16" ry="16" width="84" height="64" fill="url(#bodyGrad)" stroke="#a5b4fc" stroke-width="2.5"/>
 <circle cx="42" cy="52" r="9" fill="#0f172a" stroke="#67e8f9" stroke-width="2"/>
 <circle cx="78" cy="52" r="9" fill="#0f172a" stroke="#67e8f9" stroke-width="2"/>
 <circle cx="42" cy="52" r="3.6" fill="#67e8f9">
  <animate attributeName="r" values="2.8;3.8;2.8" dur="1.4s" repeatCount="indefinite"/>
 </circle>
 <circle cx="78" cy="52" r="3.6" fill="#67e8f9">
  <animate attributeName="r" values="3.8;2.8;3.8" dur="1.4s" repeatCount="indefinite"/>
 </circle>
 <rect x="40" y="73" width="40" height="4" rx="2" fill="#22c55e"/>
</svg>
"""

COACHING_MODES: Dict[str, Dict] = {
    "Presentation / Public Speaking": {
        "ideal_wpm": (120, 150),
        "ideal_pause": (0.10, 0.24),
        "prompt": "Try pitching an idea you care about for 20–45 seconds, focusing on vocal projection and clean pauses.",
    },
    "Interview & Self-Intro": {
        "ideal_wpm": (125, 155),
        "ideal_pause": (0.08, 0.20),
        "prompt": "Introduce yourself or walk through a recent project you built, highlighting the problem and your outcome.",
    },
    "Casual Conversation": {
        "ideal_wpm": (110, 145),
        "ideal_pause": (0.08, 0.25),
        "prompt": "Speak naturally about your day or a topic you enjoy—Fluentra will measure rhythm, warmth, and flow.",
    },
}

SAMPLE_CLIPS: Dict[str, Dict] = {
    "Sample 1 — Confident Pitch (Clear & Balanced)": {
        "text": (
            "Hello, I built Fluentra AI to help speakers hear how confident they actually sound. "
            "Instead of showing confusing audio graphs, it measures your pace, pauses, and vocal clarity, "
            "then plays back a cleaner version of your own voice along with practical coaching tips."
        ),
    },
    "Sample 2 — Nervous & Hesitant (Filler Words & Rushed)": {
        "text": (
            "Um, yeah, so like I basically wanted to build a speech app that um actually listens to how "
            "people talk. You know, sometimes when I present I sort of talk too fast and like maybe lose my flow."
        ),
    },
}

FILLER_WORDS = [
    "um", "uh", "like", "basically", "actually", "literally", "you know", "sort of", "kind of", "maybe"
]


@st.cache_resource
def load_whisper_model():
    if not HAS_WHISPER:
        return None
    return whisper.load_model("base")


def create_tts(text: str) -> Optional[io.BytesIO]:
    if not HAS_GTTS:
        return None
    try:
        tts = gTTS(text, lang="en", slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf
    except Exception:
        return None


def generate_sample_wav(text: str) -> Optional[bytes]:
    """Synthesizes a spoken WAV clip via gTTS + pydub so demo clips run real audio analysis."""
    mp3_buf = create_tts(text)
    if mp3_buf is None:
        return None
    try:
        seg = AudioSegment.from_file(mp3_buf, format="mp3")
        seg = seg.set_frame_rate(16000).set_channels(1)
        out = io.BytesIO()
        seg.export(out, format="wav")
        return out.getvalue()
    except Exception:
        return None


def preprocess_audio(raw_bytes: bytes) -> Tuple[str, float]:
    """Converts input audio to normalized 16kHz mono WAV and returns (path, duration_sec)."""
    audio = AudioSegment.from_file(io.BytesIO(raw_bytes))
    audio = normalize(audio)
    audio = audio.set_frame_rate(16000).set_channels(1)
    duration_sec = len(audio) / 1000.0
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        audio.export(tmp.name, format="wav")
        return tmp.name, duration_sec


def transcribe_audio(audio_path: str, hint_transcript: str = "") -> Tuple[str, float, str]:
    """
    Multi-tier ASR:
    1) Local Whisper (if installed) — uses real avg_logprob confidence (fixed from legacy confidence key bug)
    2) SpeechRecognition Google Web Speech (lightweight, Streamlit Cloud safe)
    3) Graceful fallback to hint_transcript if offline / silent
    """
    if HAS_WHISPER:
        try:
            model = load_whisper_model()
            if model is not None:
                res = model.transcribe(audio_path, word_timestamps=True)
                text = res.get("text", "").strip()
                segments = res.get("segments", [])
                if segments:
                    probs = [math.exp(max(-3.0, min(0.0, seg.get("avg_logprob", -0.35)))) for seg in segments]
                    avg_conf = sum(probs) / len(probs)
                else:
                    avg_conf = 0.78
                if text:
                    return text, avg_conf, "Whisper ASR"
        except Exception:
            pass

    if HAS_SR:
        try:
            recognizer = sr.Recognizer()
            with sr.AudioFile(audio_path) as source:
                audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            if text.strip():
                return text.strip(), 0.84, "SpeechRecognition ASR"
        except Exception:
            pass

    if hint_transcript.strip():
        return hint_transcript.strip(), 0.82, "Demo Transcript"
    return "", 0.65, "Audio-Only Mode"


def analyze_prosody_scipy(audio_path: str, transcript: str, duration_sec: float, asr_conf: float) -> Dict:
    """Computes real acoustic metrics using NumPy + SciPy directly on 16kHz mono PCM."""
    sr_rate, data = wavfile.read(audio_path)
    if data.ndim > 1:
        data = data[:, 0]
    y = data.astype(np.float32)
    max_amp = np.max(np.abs(y)) if y.size else 1.0
    if max_amp > 0:
        y = y / max_amp

    # Frame-level RMS energy (50ms windows)
    win = max(1, int(sr_rate * 0.05))
    n_frames = len(y) // win
    if n_frames == 0:
        return {
            "pitch_mean": 165.0,
            "pitch_std": 18.0,
            "pace_wpm": 0.0,
            "pause_ratio": 0.2,
            "energy_stability": 70.0,
            "confidence": asr_conf,
        }

    frames = y[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    silence_thresh = max(0.02, float(np.percentile(rms, 85)) * 0.14)
    silent_frames = int(np.sum(rms < silence_thresh))
    pause_ratio = silent_frames / max(1, n_frames)

    # Energy consistency across voiced frames
    voiced_rms = rms[rms >= silence_thresh]
    if voiced_rms.size > 2:
        cv = float(np.std(voiced_rms) / max(1e-5, np.mean(voiced_rms)))
        energy_stability = max(45.0, min(98.0, 96.0 - cv * 35.0))
    else:
        energy_stability = 65.0

    # Fundamental pitch estimation via autocorrelation on voiced frames
    pitches = []
    min_lag = max(1, int(sr_rate / 320))  # 320 Hz max
    max_lag = max(min_lag + 1, int(sr_rate / 75))  # 75 Hz min
    for idx in range(0, n_frames, 2):
        if rms[idx] < silence_thresh:
            continue
        frame = frames[idx] - np.mean(frames[idx])
        corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
        if len(corr) > max_lag and corr[0] > 0:
            segment = corr[min_lag:max_lag]
            peak_idx = int(np.argmax(segment)) + min_lag
            if corr[peak_idx] > 0.3 * corr[0]:
                pitches.append(sr_rate / peak_idx)

    pitch_mean = float(np.mean(pitches)) if pitches else 165.0
    pitch_std = float(np.std(pitches)) if len(pitches) > 2 else 18.0

    words = re.findall(r"\b[\w'-]+\b", transcript)
    pace_wpm = (len(words) / max(duration_sec / 60.0, 0.05)) if words else 0.0

    return {
        "pitch_mean": pitch_mean,
        "pitch_std": pitch_std,
        "pace_wpm": pace_wpm,
        "pause_ratio": pause_ratio,
        "energy_stability": energy_stability,
        "confidence": asr_conf,
    }


def detect_fillers(transcript: str) -> List[str]:
    lower = transcript.lower()
    found: List[str] = []
    for fw in FILLER_WORDS:
        found.extend(re.findall(rf"\b{re.escape(fw)}\b", lower))
    return found


def highlight_fillers_html(transcript: str) -> str:
    if not transcript.strip():
        return "<em>No spoken transcript captured — acoustic metrics calculated from waveform.</em>"
    escaped = transcript.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for fw in sorted(FILLER_WORDS, key=len, reverse=True):
        pattern = re.compile(rf"\b({re.escape(fw)})\b", re.IGNORECASE)
        escaped = pattern.sub(r'<span class="filler-pill">\1</span>', escaped)
    return escaped


def compute_scores(prosody: Dict, fillers: List[str], mode_cfg: Dict) -> Dict:
    low_wpm, high_wpm = mode_cfg["ideal_wpm"]
    mid_wpm = (low_wpm + high_wpm) / 2.0
    pace = prosody["pace_wpm"]

    if pace == 0:
        pace_score = 72.0
    elif low_wpm <= pace <= high_wpm:
        pace_score = 94.0 - abs(pace - mid_wpm) * 0.3
    else:
        dist = min(abs(pace - low_wpm), abs(pace - high_wpm))
        pace_score = max(42.0, 88.0 - dist * 0.9)

    low_p, high_p = mode_cfg["ideal_pause"]
    p_ratio = prosody["pause_ratio"]
    if low_p <= p_ratio <= high_p:
        pause_score = 92.0
    else:
        p_dist = min(abs(p_ratio - low_p), abs(p_ratio - high_p))
        pause_score = max(40.0, 88.0 - p_dist * 160.0)

    filler_penalty = len(fillers) * 5.5
    clarity_score = max(45.0, min(98.0, prosody["confidence"] * 100.0 * 0.65 + prosody["energy_stability"] * 0.35 - filler_penalty * 0.4))
    confidence_score = max(40.0, min(98.0, clarity_score * 0.40 + pace_score * 0.25 + pause_score * 0.20 + prosody["energy_stability"] * 0.15 - filler_penalty * 0.6))
    overall_score = max(40.0, min(99.0, confidence_score * 0.50 + clarity_score * 0.30 + pace_score * 0.20))

    return {
        "overall": round(overall_score),
        "confidence": round(confidence_score),
        "clarity": round(clarity_score),
        "pace_score": round(pace_score),
        "pause_score": round(pause_score),
    }


def generate_voice_feedback(scores: Dict, prosody: Dict, fillers: List[str], mode_name: str, mode_cfg: Dict) -> Tuple[str, List[str]]:
    overall = scores["overall"]
    pace = prosody["pace_wpm"]
    pauses = prosody["pause_ratio"]
    low_wpm, high_wpm = mode_cfg["ideal_wpm"]

    if overall >= 85:
        opening = f"Strong {mode_name} delivery. You sound composed, clear, and easy to follow."
    elif overall >= 70:
        opening = f"Solid foundation for {mode_name}. Tightening one or two pacing habits will make this sound effortless."
    else:
        opening = f"Good starting take for {mode_name}. Let's reduce hesitation and lock in a steady rhythm."

    tips: List[str] = []
    if pace > 0:
        if pace < low_wpm:
            pace_line = f"Your pace is {pace:.0f} words per minute, slightly slow for {mode_name} (target {low_wpm}–{high_wpm} WPM)."
            tips.append(f"Pick up energy slightly to reach {low_wpm}–{high_wpm} WPM.")
        elif pace > high_wpm:
            pace_line = f"Your pace is {pace:.0f} words per minute, slightly rushed (target {low_wpm}–{high_wpm} WPM)."
            tips.append("Slow down slightly on key nouns and numbers so ideas land clearly.")
        else:
            pace_line = f"Your pace of {pace:.0f} words per minute sits right inside the ideal {low_wpm}–{high_wpm} WPM window."
            tips.append(f"Maintain your {pace:.0f} WPM rhythm—it sounds natural and assured.")
    else:
        pace_line = "Vocal energy and pacing rhythm were analyzed directly from your waveform."

    if pauses > mode_cfg["ideal_pause"][1]:
        pause_line = f"Pause ratio is {pauses*100:.0f}%, meaning a few longer dead-air gaps break momentum."
        tips.append("Listen to the Enhanced Voice playback below to hear tighter 300ms transitions.")
    elif pauses < mode_cfg["ideal_pause"][0]:
        pause_line = f"Pause ratio is only {pauses*100:.0f}%. Adding brief 0.4s breaths between sentences adds authority."
        tips.append("Insert a clean half-second pause after every main point.")
    else:
        pause_line = f"Your pause ratio ({pauses*100:.0f}%) gives listeners clean breathing room between thoughts."

    if fillers:
        unique_f = ", ".join(sorted(set(fillers)))
        filler_line = f"I spotted {len(fillers)} filler words ({unique_f}). Replacing fillers with silent pauses instantly boosts perceived confidence."
        tips.append(f"Replace fillers ({unique_f}) with a silent breath.")
    else:
        filler_line = "Zero filler words detected—your phrasing sounds clean and intentional."

    if prosody["pitch_std"] < 14:
        tips.append("Add slight vocal pitch inflection on key words to avoid sounding flat.")

    spoken_summary = " ".join([opening, pace_line, pause_line, filler_line])
    return spoken_summary, tips


def enhance_voice_audio(audio_path: str) -> io.BytesIO:
    """
    Upgraded voice enhancement:
    1) Compresses awkward dead-air pauses (>650ms silence) into smooth 280ms natural breath pauses
    2) Normalizes loudness consistently so playback sounds crisp and studio-clean
    """
    audio = AudioSegment.from_file(audio_path)
    audio = normalize(audio).set_frame_rate(16000).set_channels(1)
    try:
        chunks = split_on_silence(
            audio,
            min_silence_len=650,
            silence_thresh=audio.dBFS - 18,
            keep_silence=140,
        )
        if chunks and len(chunks) > 1:
            breath = AudioSegment.silent(duration=220, frame_rate=16000)
            rebuilt = chunks[0]
            for c in chunks[1:]:
                rebuilt += breath + c
            enhanced = normalize(rebuilt)
        else:
            enhanced = audio
    except Exception:
        enhanced = audio

    buf = io.BytesIO()
    enhanced.export(buf, format="wav")
    buf.seek(0)
    return buf


def build_ideal_fluent_script(transcript: str) -> str:
    """Removes filler words and tightens phrasing so the voice clone speaks cleanly."""
    if not transcript.strip():
        return ""
    cleaned = transcript
    for fw in sorted(FILLER_WORDS, key=len, reverse=True):
        cleaned = re.sub(rf"\b{re.escape(fw)}\b[\s,]*", " ", cleaned, flags=re.IGNORECASE)
    # Remove leading conversational stumbles like "yeah, so" / "so,"
    cleaned = re.sub(r"^(yeah|so|well|okay)[\s,]+", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def clone_voice_elevenlabs(audio_path: str, ideal_script: str, api_key: str) -> Tuple[Optional[io.BytesIO], str]:
    """
    Privacy-first zero-shot voice clone via ElevenLabs Instant Voice Cloning:
    1) Creates temporary voice from user's WAV
    2) Synthesizes the filler-free ideal script in the user's own voice
    3) Immediately deletes the temporary voice ID
    """
    if not api_key.strip() or not ideal_script.strip():
        return None, "Missing API key or transcript."
    headers = {"xi-api-key": api_key.strip()}
    voice_id = None
    try:
        with open(audio_path, "rb") as f:
            add_resp = requests.post(
                "https://api.elevenlabs.io/v1/voices/add",
                headers=headers,
                data={"name": f"fluentra_temp_{int(datetime.now().timestamp())}"},
                files={"files": ("sample.wav", f, "audio/wav")},
                timeout=25,
            )
        if add_resp.status_code != 200:
            return None, f"Voice clone API returned {add_resp.status_code}."
        voice_id = add_resp.json().get("voice_id")
        if not voice_id:
            return None, "Could not obtain temporary voice_id."

        tts_resp = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "text": ideal_script,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {"stability": 0.58, "similarity_boost": 0.85},
            },
            timeout=30,
        )
        if tts_resp.status_code != 200:
            return None, f"TTS synthesis returned {tts_resp.status_code}."
        buf = io.BytesIO(tts_resp.content)
        buf.seek(0)
        return buf, "ElevenLabs Instant Voice Clone (User Voice · Ephemeral)"
    except Exception as exc:
        return None, f"Voice clone fallback ({exc})."
    finally:
        if voice_id:
            try:
                requests.delete(
                    f"https://api.elevenlabs.io/v1/voices/{voice_id}",
                    headers=headers,
                    timeout=10,
                )
            except Exception:
                pass


def generate_ideal_voice_twin(
    audio_path: str,
    ideal_script: str,
    prosody: Dict,
    elevenlabs_key: str = "",
) -> Tuple[Optional[io.BytesIO], str, str]:
    """
    Generates the 'Ideal Delivery Twin':
    - If ElevenLabs key is provided: clones the user's real voice speaking the filler-free script.
    - Otherwise: generates the filler-free Ideal Script audio gently pitch-aligned toward the user's pitch.
    """
    if elevenlabs_key.strip():
        cloned_buf, status = clone_voice_elevenlabs(audio_path, ideal_script, elevenlabs_key)
        if cloned_buf is not None:
            return cloned_buf, "audio/mp3", status

    tts_mp3 = create_tts(ideal_script)
    if tts_mp3 is None:
        return None, "audio/wav", "Ideal script preview unavailable offline."

    try:
        seg = AudioSegment.from_file(tts_mp3, format="mp3").set_frame_rate(16000).set_channels(1)
        # Gentle pitch-alignment toward user's measured pitch_mean (clamped safely within +/- 15%)
        user_pitch = float(prosody.get("pitch_mean", 185.0))
        ref_pitch = 195.0
        ratio = max(0.88, min(1.12, user_pitch / ref_pitch))
        if abs(ratio - 1.0) > 0.03:
            shifted_rate = int(seg.frame_rate * ratio)
            seg = seg._spawn(seg.raw_data, overrides={"frame_rate": shifted_rate}).set_frame_rate(16000)
        seg = normalize(seg)
        out = io.BytesIO()
        seg.export(out, format="wav")
        out.seek(0)
        return out, "audio/wav", "Fluentra Ideal Delivery Twin (Zero Fillers · Pitch-Aligned)"
    except Exception:
        tts_mp3.seek(0)
        return tts_mp3, "audio/mp3", "Fluentra Ideal Delivery Twin (Zero Fillers)"


# ---------- Session State ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Sidebar: Privacy-First Voice Clone Settings ----------
with st.sidebar:
    st.markdown("### 🧬 Voice Clone Twin")
    st.caption(
        "Hear **your own ideas** spoken back with zero filler words, crisp pronunciation, and balanced pacing."
    )
    eleven_key = st.text_input(
        "ElevenLabs API Key (Optional)",
        value=os.environ.get("ELEVENLABS_API_KEY", ""),
        type="password",
        help="Add an ElevenLabs key to enable true zero-shot biometric voice cloning (temporary voice is deleted right after synthesis).",
    )
    if eleven_key.strip():
        st.success("True Biometric Voice Cloning: Active")
    else:
        st.info("Running Pitch-Aligned Ideal Twin (add ElevenLabs key above for 1:1 voice cloning).")

# ---------- Header ----------
st.markdown(
    """
<div class="hero-wrap">
  <div class="header-title">Fluentra <span class="header-accent">AI</span></div>
  <div class="subtitle">Your personal AI speech mentor — I listen, analyze your delivery, and play back a clearer version of your own voice.</div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------- Top Controls: Coaching Mode + Intro ----------
top_c1, top_c2 = st.columns([1.6, 1.0], gap="medium")
with top_c1:
    mode_name = st.selectbox("Coaching Mode", list(COACHING_MODES.keys()))
    mode_cfg = COACHING_MODES[mode_name]
    st.caption(f"🎯 **Suggested Prompt:** {mode_cfg['prompt']}")

with top_c2:
    if st.button("🔊 Play Mentor Greeting", use_container_width=True):
        intro_text = (
            "Hello, I am Fluentra, your personal AI speech mentor. "
            "Record twenty to forty seconds of speech, and I will analyze your clarity, pace, pauses, and confidence."
        )
        tts_buf = create_tts(intro_text)
        if tts_buf:
            st.audio(tts_buf, format="audio/mp3")

# ---------- Input Tabs (Mic, Sample Clip, Upload) ----------
tab_mic, tab_sample, tab_upload = st.tabs(
    ["🎙️ Record with Mic", "✨ Try Instant Sample Clip", "📁 Upload Audio File"]
)

raw_audio_bytes: Optional[bytes] = None
hint_transcript = ""
source_label = ""

with tab_mic:
    mic_audio = st.audio_input("Tap the microphone and speak naturally for 15–45 seconds")
    if mic_audio is not None:
        raw_audio_bytes = mic_audio.getvalue()
        source_label = "Microphone Recording"

with tab_sample:
    sample_name = st.selectbox("Choose a sample take to test Fluentra's speech engine:", list(SAMPLE_CLIPS.keys()))
    sample_info = SAMPLE_CLIPS[sample_name]
    st.caption(f"Script: *\"{sample_info['text']}\"*")
    if st.button("Run Speech Analysis on Sample Clip", type="primary"):
        with st.spinner("Synthesizing spoken audio sample..."):
            wav_sample = generate_sample_wav(sample_info["text"])
        if wav_sample:
            st.session_state["active_sample_wav"] = wav_sample
            st.session_state["active_sample_text"] = sample_info["text"]
            st.session_state["active_sample_name"] = sample_name
        else:
            st.error("Unable to synthesize audio sample right now (check internet for gTTS or use Mic/Upload).")

    if "active_sample_wav" in st.session_state and raw_audio_bytes is None:
        raw_audio_bytes = st.session_state["active_sample_wav"]
        hint_transcript = st.session_state["active_sample_text"]
        source_label = st.session_state["active_sample_name"]

with tab_upload:
    uploaded = st.file_uploader("Upload a WAV, MP3, or M4A recording", type=["wav", "mp3", "m4a", "ogg"])
    if uploaded is not None:
        raw_audio_bytes = uploaded.getvalue()
        source_label = f"Uploaded: {uploaded.name}"

# ---------- Analysis Pipeline ----------
if raw_audio_bytes is not None:
    with st.spinner("Listening & analyzing speech signals..."):
        audio_path, duration_sec = preprocess_audio(raw_audio_bytes)
        transcript, asr_conf, asr_engine = transcribe_audio(audio_path, hint_transcript)
        prosody = analyze_prosody_scipy(audio_path, transcript, duration_sec, asr_conf)
        fillers = detect_fillers(transcript)
        scores = compute_scores(prosody, fillers, mode_cfg)
        feedback_text, action_tips = generate_voice_feedback(scores, prosody, fillers, mode_name, mode_cfg)
        enhanced_buf = enhance_voice_audio(audio_path)
        feedback_audio = create_tts(feedback_text)

    # Save unique attempt into session history
    sig = f"{source_label}-{duration_sec:.2f}-{scores['overall']}"
    if not st.session_state.history or st.session_state.history[-1]["sig"] != sig:
        st.session_state.history.append(
            {
                "sig": sig,
                "time": datetime.now().strftime("%H:%M:%S"),
                "mode": mode_name,
                "overall": scores["overall"],
                "confidence": scores["confidence"],
                "clarity": scores["clarity"],
                "pace": round(prosody["pace_wpm"]),
                "fillers": len(fillers),
            }
        )

    # ---------- Mentor Feedback Card ----------
    st.markdown(
        f"""
<div class="teacher-message" style="display:flex; align-items:flex-start; gap:14px;">
  <div style="flex-shrink:0;">{ROBOT_SVG}</div>
  <div>
    <div style="font-weight:700; font-size:1rem; color:#93c5fd; margin-bottom:4px;">
      Fluentra Coach Report · <span style="font-weight:500; color:#cbd5e1; font-size:0.85rem;">{source_label} ({duration_sec:.1f}s · {asr_engine})</span>
    </div>
    <div>{feedback_text}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if feedback_audio:
        st.caption("🔊 Listen to Fluentra's spoken coaching:")
        st.audio(feedback_audio, format="audio/mp3")

    # ---------- 5 Score Cards ----------
    s1, s2, s3, s4, s5 = st.columns(5)
    cards = [
        (s1, f"{scores['overall']}%", "Overall"),
        (s2, f"{scores['confidence']}%", "Confidence"),
        (s3, f"{scores['clarity']}%", "Clarity"),
        (s4, f"{prosody['pace_wpm']:.0f}", "Pace (WPM)"),
        (s5, f"{prosody['pitch_mean']:.0f} Hz", "Avg Pitch"),
    ]
    for col, val, lbl in cards:
        with col:
            st.markdown(
                f'<div class="score-card"><div class="score-number">{val}</div><div class="score-label">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ---------- Original vs Enhanced vs Ideal Cloned Voice ----------
    ideal_script = build_ideal_fluent_script(transcript)
    ideal_twin_buf, ideal_mime, ideal_label = generate_ideal_voice_twin(
        audio_path,
        ideal_script,
        prosody,
        eleven_key,
    )

    v1, v2, v3 = st.columns(3, gap="medium")
    with v1:
        st.markdown("**🎙️ 1. Original Recording**")
        st.audio(raw_audio_bytes)
    with v2:
        st.markdown("**✨ 2. Enhanced Your Voice** *(normalized + tightened pauses)*")
        st.audio(enhanced_buf, format="audio/wav")
    with v3:
        st.markdown(f"**🧬 3. Ideal Cloned Delivery** *({ideal_label})*")
        if ideal_twin_buf:
            st.audio(ideal_twin_buf, format=ideal_mime)
        else:
            st.caption("Speak or test a sample clip to generate your ideal delivery twin.")

    if ideal_script and ideal_script.lower() != transcript.lower():
        st.markdown(
            f"""
<div class="teacher-message" style="border-color: rgba(20, 184, 166, 0.45); background: rgba(15, 23, 42, 0.9);">
  <div style="font-size:0.78rem; font-weight:700; color:#5eead4; text-transform:uppercase; margin-bottom:4px;">
    Polished Script Used for Your Ideal Voice Twin (Fillers Removed)
  </div>
  <div style="color:#f1f5f9;">"{ideal_script}"</div>
</div>
""",
            unsafe_allow_html=True,
        )

    # ---------- Chart + Actionable Tips ----------
    ch_col, tip_col = st.columns([1.25, 1.0], gap="large")
    with ch_col:
        metrics_names = ["Overall", "Confidence", "Clarity", "Pace Fit", "Pause Flow"]
        metrics_values = [
            scores["overall"],
            scores["confidence"],
            scores["clarity"],
            scores["pace_score"],
            scores["pause_score"],
        ]
        fig, ax = plt.subplots(figsize=(5.4, 2.3))
        bars = ax.bar(
            metrics_names,
            metrics_values,
            color=["#3b82f6", "#6366f1", "#14b8a6", "#0ea5e9", "#a855f7"],
            width=0.52,
        )
        ax.set_ylim(0, 108)
        ax.set_facecolor("#0b1120")
        fig.patch.set_facecolor("#030712")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for bar, val in zip(bars, metrics_values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=8,
                fontweight="bold",
            )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tip_col:
        st.markdown("**💡 Concrete Next Steps**")
        for tip in action_tips:
            st.markdown(f"- {tip}")

        report_txt = (
            f"FLUENTRA AI — SPEECH COACHING REPORT\n"
            f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"Mode: {mode_name}\n"
            f"Overall: {scores['overall']}% | Confidence: {scores['confidence']}% | Clarity: {scores['clarity']}%\n"
            f"Pace: {prosody['pace_wpm']:.0f} WPM | Pause Ratio: {prosody['pause_ratio']*100:.0f}% | Avg Pitch: {prosody['pitch_mean']:.0f} Hz\n"
            f"Fillers ({len(fillers)}): {', '.join(sorted(set(fillers))) or 'None'}\n\n"
            f"Coach Summary:\n{feedback_text}\n\n"
            f"Action Items:\n" + "\n".join(f"- {t}" for t in action_tips) + f"\n\nTranscript:\n{transcript}\n"
        )
        st.download_button(
            "📄 Download Speech Report (.txt)",
            data=report_txt,
            file_name="fluentra-speech-report.txt",
            mime="text/plain",
            use_container_width=True,
        )

    # ---------- Transcript with Highlighted Fillers ----------
    with st.expander("📝 Transcript & Filler-Word Radar", expanded=True):
        st.markdown(highlight_fillers_html(transcript), unsafe_allow_html=True)

    # ---------- Session Progress History ----------
    if len(st.session_state.history) > 0:
        with st.expander(f"📈 Session Progress ({len(st.session_state.history)} takes)", expanded=False):
            for idx, item in enumerate(reversed(st.session_state.history), 1):
                st.write(
                    f"**Take #{len(st.session_state.history) - idx + 1}** ({item['time']} · {item['mode']}) — "
                    f"Overall **{item['overall']}%**, Confidence **{item['confidence']}%**, "
                    f"Pace **{item['pace']} WPM**, Fillers **{item['fillers']}**"
                )

    if os.path.exists(audio_path):
        os.unlink(audio_path)
