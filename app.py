import streamlit as st
import whisper
import librosa
import numpy as np
from pydub import AudioSegment
from pydub.effects import normalize, speedup
import tempfile
import os
from gtts import gTTS
import io
import noisereduce as nr
import soundfile as sf
from audio_recorder_streamlit import audio_recorder
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fluentra AI", page_icon="🤖", layout="wide")

# ---------- CSS ----------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600&display=swap');
    * { font-family: 'Orbitron', sans-serif; }
    body { background-color: #030712; }

    .header-title {
        color: #e5e7ff; font-size: 2rem; font-weight: 600;
        margin: 0.3rem 0 0.1rem 0; text-align:center;
    }
    .subtitle {
        color: #9ca3ff; font-size: 0.85rem; margin-bottom: 0.4rem; text-align:center;
    }
    .teacher-message {
        background: radial-gradient(circle at top left, #3b82f6 0%, #111827 55%, #020617 100%);
        color: #e5e7ff; border-radius: 14px;
        padding: 10px 14px; margin: 6px 0 8px 0;
        font-size: 0.9rem; box-shadow: 0 0 20px rgba(59,130,246,0.35);
        border: 1px solid rgba(96,165,250,0.6);
    }
    .score-card {
        background: #020617; border-radius: 10px;
        padding: 8px; text-align: center;
        box-shadow: 0 0 12px rgba(15,23,42,0.9);
        border: 1px solid #1d4ed8;
    }
    .score-number {
        font-size: 1.4rem; font-weight: 700; color: #60a5fa; margin-bottom: 0.05rem;
    }
    .score-label {
        font-size: 0.75rem; color: #9ca3ff;
    }
</style>
""", unsafe_allow_html=True)

# ROBOT SVG (missing 'c' in circle tags)
ROBOT_SVG = """
<svg width="48" height="48" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
 <defs>
  <linearGradient id="bodyGrad" x1="0" x2="1" y1="0" y2="1">
   <stop offset="0%" stop-color="#4f46e5"/>
   <stop offset="100%" stop-color="#0f172a"/>
  </linearGradient>
 </defs>
 <rect x="18" y="28" rx="16" ry="16" width="84" height="64" fill="url(#bodyGrad)" stroke="#a5b4fc" stroke-width="2"/>
 <circle cx="42" cy="52" r="9" fill="#0f172a" stroke="#a5f3fc" stroke-width="2"/>
 <circle cx="78" cy="52" r="9" fill="#0f172a" stroke="#a5f3fc" stroke-width="2"/>
 <circle cx="42" cy="52" r="3.6" fill="#a5f3fc">
  <animate attributeName="r" values="3;3.6;3" dur="1.2s" repeatCount="indefinite"/>
 </circle>
 <circle cx="78" cy="52" r="3.6" fill="#a5f3fc">
  <animate attributeName="r" values="3.6;3;3.6" dur="1.2s" repeatCount="indefinite"/>
 </circle>
 <rect x="40" y="73" width="40" height="4" rx="2" fill="#22c55e"/>
</svg>
"""

def robot_small():
    return f'<div style="width:48px; height:48px; margin-right:6px;">{ROBOT_SVG}</div>'

# ALL ORIGINAL FUNCTIONS
@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")

def create_tts(text: str) -> io.BytesIO:
    tts = gTTS(text, lang="en", slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf

@st.cache_data
def preprocess_audio(file_obj):
    audio = AudioSegment.from_file(file_obj)
    audio = normalize(audio)
    audio = audio.strip_silence(silence_thresh=-40, silence_len=500)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        audio.export(tmp.name, format="wav", parameters=["-ar", "16000", "-ac", "1"])
        return tmp.name

def reduce_noise(audio_path):
    y, sr = sf.read(audio_path)
    y_denoised = nr.reduce_noise(y=y, sr=sr)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, y_denoised, sr)
        return tmp.name

def transcribe_audio(audio_path):
    model = load_whisper_model()
    res = model.transcribe(audio_path, word_timestamps=True)
    text = res["text"]
    segments = res["segments"]
    confidences = [seg.get("confidence", 0.5) for seg in segments]
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.5
    return text, segments, avg_conf

def analyze_prosody(audio_path, transcript, segments, confidence):
    y, sr = librosa.load(audio_path, sr=16000)
    if y.size == 0:
        return {'pitch_mean': 150, 'pace_wpm': 0, 'avg_duration': 0, 'pause_ratio': 0.5, 'confidence': confidence}
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr, fmin=75, fmax=300)
    pitch_vals = pitches[magnitudes > np.median(magnitudes)]
    pitch_mean = np.mean(pitch_vals[pitch_vals > 0]) if len(pitch_vals[pitch_vals > 0]) else 150

    words = len(transcript.split())
    duration = librosa.get_duration(y=y, sr=sr)
    pace_wpm = (words / duration) * 60 if duration > 0 else 0
    seg_durs = [seg["end"] - seg["start"] for seg in segments]
    avg_duration = np.mean(seg_durs) if seg_durs else 0
    intervals = librosa.effects.split(y, top_db=20)
    speech_dur = sum(end - start for start, end in intervals) / sr if sr > 0 else 0
    total_dur = len(y) / sr if sr > 0 else 1
    pause_ratio = 1 - (speech_dur / total_dur if total_dur > 0 else 0)

    return {
        "pitch_mean": pitch_mean,
        "pace_wpm": pace_wpm,
        "avg_duration": avg_duration,
        "pause_ratio": pause_ratio,
        "confidence": confidence,
    }

def pronunciation_feedback(transcript, segments, prosody):
    pace_var = np.var([seg["end"] - seg["start"] for seg in segments])
    pron_score = (prosody["confidence"] * 100) * max(0, 1 - abs(prosody["pace_wpm"] - 130) / 130)
    pron_score = max(0, min(100, pron_score - (pace_var * 10)))
    return pron_score

def calculate_personalized_confidence(pron_score, prosody):
    pace_score = 100 if 110 <= prosody["pace_wpm"] <= 150 else 70
    pause_score = 100 * (1 - prosody["pause_ratio"])
    model_conf = prosody["confidence"] * 100
    combined = pron_score * 0.4 + pace_score * 0.2 + pause_score * 0.2 + model_conf * 0.2
    return min(100, combined)

def generate_voice_feedback(score, prosody, pron_score, confidence, transcript):
    pace = prosody["pace_wpm"]
    pauses = prosody["pause_ratio"]

    if score > 85:
        opening = "This sounded very natural, almost like a trained speaker."
    elif score > 70:
        opening = "You already have a solid base. With a bit more control, this will sound excellent."
    elif score > 50:
        opening = "You have a good start. Your ideas are clear; now we sharpen the delivery."
    else:
        opening = "I can hear the potential in your voice. Let's fix a few things and push you higher."

    if confidence > 75:
        conf_line = f"Your confidence, around {confidence:.0f} percent, is strong. You sound sure about what you say."
    elif confidence > 50:
        conf_line = f"Your confidence is about {confidence:.0f} percent. Sometimes your voice dips slightly, but overall you hold your ground."
    else:
        conf_line = f"Your confidence is around {confidence:.0f} percent. There are moments where the voice becomes softer, as if you are unsure—practice will fix this quickly."

    if pron_score > 80:
        pron_line = f"Pronunciation is a clear strength at {pron_score:.0f} percent. Most of your words are easy to understand."
    elif pron_score > 60:
        pron_line = f"Pronunciation sits around {pron_score:.0f} percent. Listeners can follow you, but a few words blend together or lose clarity."
    else:
        pron_line = f"Pronunciation is about {pron_score:.0f} percent. Some words get blurred; slowing down and opening your mouth a bit more on key syllables will help a lot."

    if pace < 100:
        pace_line = f"Your pace is about {pace:.0f} words per minute, which feels slightly slow. Add a little more energy so the listener stays engaged."
    elif pace > 160:
        pace_line = f"Your pace is about {pace:.0f} words per minute, which is quite fast. Important words may be flying past; give them a fraction more time."
    else:
        pace_line = f"Your pace, near {pace:.0f} words per minute, is in a very comfortable range. This is a good rhythm to keep."

    if pauses > 0.25:
        pause_line = "There are a few longer pauses that make the speech feel slightly broken. Try shorter pauses that still give space to breathe."
    elif pauses < 0.05:
        pause_line = "You hardly pause at all. Adding tiny breaks between ideas will make you sound more thoughtful, not less confident."
    else:
        pause_line = "Your use of pauses feels balanced, which helps the listener process each idea."

    closing = "Every recording you make here becomes training data for your own voice. Keep speaking to me and we will push that score higher step by step."

    return " ".join([opening, conf_line, pron_line, pace_line, pause_line, closing])

def edit_user_voice_for_fluency(audio_path, segments, prosody, transcript, target_pace=130):
    denoised_path = reduce_noise(audio_path)
    audio = AudioSegment.from_file(denoised_path)
    os.unlink(denoised_path)

    model = load_whisper_model()
    result = model.transcribe(audio_path, word_timestamps=True)
    words = []
    if "words" in result:
        words = result["words"]
    elif "segments" in result:
        for seg in result["segments"]:
            if "words" in seg:
                words.extend(seg["words"])

    fillers = {"um", "uh", "like", "you know", "er", "ah", "so", "well"}
    cut_intervals = []
    for word in words:
        if isinstance(word, dict):
            text = word.get("word", word.get("text", "")).lower().strip(".,!? ")
            start = word.get("start", None)
            end = word.get("end", None)
            if text in fillers and start is not None and end is not None:
                # Add 40 ms safety on both sides
                s = max(0, int(start * 1000) - 40)
                e = int(end * 1000) + 40
                cut_intervals.append((s, e))

    enhanced_audio = AudioSegment.empty()
    last = 0
    for start, end in sorted(cut_intervals):
        if start > last:
            enhanced_audio += audio[last:int(start)]
        last = int(end)
    if last < len(audio):
        enhanced_audio += audio[last:]
    if len(enhanced_audio) == 0:
        enhanced_audio = audio

    current_pace = prosody["pace_wpm"] if prosody["pace_wpm"] > 0 else target_pace
    speed_factor = target_pace / current_pace
    
    # Clamp speed factor to avoid glitches
    speed_factor = max(0.8, min(1.25, speed_factor))
    
    if abs(speed_factor - 1.0) > 0.1:
        try:
            enhanced_audio = speedup(enhanced_audio, playback_speed=speed_factor, chunk_size=150)
        except Exception:
            pass  # fall back to original segment order
    
    # Fallback if audio became too short or empty
    if len(enhanced_audio) < 500:  # less than 0.5 sec
        enhanced_audio = audio
    
    enhanced_audio = normalize(enhanced_audio).set_frame_rate(16000).set_channels(1)
    buf = io.BytesIO()
    enhanced_audio.export(buf, format="wav")
    buf.seek(0)
    return buf

# ---------- MAIN LAYOUT ----------
st.markdown('<div class="header-title">Fluentra AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Your Personal voice mentor. I listen, analyze and coach your speech.</div>', unsafe_allow_html=True)

if "intro_done" not in st.session_state:
    st.session_state.intro_done = True
    intro_text = "Hello, I am Fluentra, your speaking AI Communication mentor. Tap the microphone, talk for twenty to sixty seconds, and I will analyze your voice like a real mentor."
    st.audio(create_tts(intro_text), format="audio/mp3")

# ---------- Recorder ----------
audio_bytes = audio_recorder(
    text="🎙️ Click to speak",
    recording_color="#3b82f6",
    neutral_color="#6b7280",
    icon_size="2x",
    pause_threshold=2.0,
)

if audio_bytes:
    st.audio(audio_bytes, format="audio/wav")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_bytes)
        recorded_path = tmp.name

    thinking_text = "Give me a moment to carefully listen and analyze your speech."
    st.audio(create_tts(thinking_text), format="audio/mp3")

    with st.spinner("Analyzing..."):
        audio_path = preprocess_audio(recorded_path)
        transcript, segments, confidence = transcribe_audio(audio_path)
        prosody = analyze_prosody(audio_path, transcript, segments, confidence)
        pron_score = pronunciation_feedback(transcript, segments, prosody)
        personalized_conf = calculate_personalized_confidence(pron_score, prosody)
        overall_score = min(100, (personalized_conf + pron_score) / 2)
        enhanced_voice = edit_user_voice_for_fluency(audio_path, segments, prosody, transcript)
        feedback_text = generate_voice_feedback(overall_score, prosody, pron_score, personalized_conf, transcript)
        feedback_audio = create_tts(feedback_text)

    # Feedback
    feedback_intro = robot_small() + '<div><strong>Fluentra (analysis complete):</strong><br>I have listened to your recording. Here is your personalized coaching report.</div>'
    st.markdown(f'<div class="teacher-message" style="display:flex; align-items:center; gap:10px;">{feedback_intro}</div>', unsafe_allow_html=True)

    feedback_html = feedback_text.replace("\n\n", "<br><br>")
    st.markdown(f'<div class="teacher-message">{feedback_html}</div>', unsafe_allow_html=True)
    st.audio(feedback_audio, format="audio/mp3")

    # Scores
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(f'<div class="score-card"><div class="score-number">{overall_score:.0f}%</div><div class="score-label">Overall</div></div>', unsafe_allow_html=True)
    with s2:
        st.markdown(f'<div class="score-card"><div class="score-number">{personalized_conf:.0f}%</div><div class="score-label">Confidence</div></div>', unsafe_allow_html=True)
    with s3:
        st.markdown(f'<div class="score-card"><div class="score-number">{pron_score:.0f}%</div><div class="score-label">Pronunciation</div></div>', unsafe_allow_html=True)
    with s4:
        st.markdown(f'<div class="score-card"><div class="score-number">{prosody["pace_wpm"]:.0f}</div><div class="score-label">Pace (WPM)</div></div>', unsafe_allow_html=True)

    # Enhanced voice
    st.markdown('<div class="teacher-message"><strong>Enhanced voice:</strong> this is your own voice but in a better version.</div>', unsafe_allow_html=True)
    st.audio(enhanced_voice, format="audio/wav")

    # Chart
    metrics_names = ["Overall", "Conf", "Pronun", "Pace(norm)", "Pause(rev)"]
    pace_norm = max(0, min(100, 100 - abs(prosody["pace_wpm"] - 130)))
    pause_rev = max(0, min(100, (1 - prosody["pause_ratio"]) * 100))
    metrics_values = [overall_score, personalized_conf, pron_score, pace_norm, pause_rev]

    fig, ax = plt.subplots(figsize=(5, 1.6))
    bars = ax.bar(metrics_names, metrics_values,
                  color=["#6366f1", "#22c55e", "#f97316", "#0ea5e9", "#a855f7"],
                  width=0.55)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score", fontsize=7)
    ax.set_facecolor("#020617")
    fig.patch.set_facecolor("#030712")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#4b5563")
    ax.spines["bottom"].set_color("#4b5563")
    ax.tick_params(colors="white", labelsize=7)
    ax.yaxis.label.set_color("white")
    for bar, val in zip(bars, metrics_values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 1.5,
                f"{val:.0f}", ha="center", va="bottom",
                color="white", fontsize=7)
    st.pyplot(fig, use_container_width=True)

    with st.expander("Transcript"):
        st.write(transcript)

    os.unlink(audio_path)
    os.unlink(recorded_path)
