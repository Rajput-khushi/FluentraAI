# 🤖 FLUENTRA AI – Your Personal Speech Coach

Fluentra AI is an interactive voice mentor that listens to your speech, analyzes how you talk, and plays back an enhanced version of your own voice.

## 🌐 Live Demo

Try Fluentra AI in your browser (no install needed):

👉 https://fluentraai.streamlit.app/
(Rerun if mic is not visible)

---

## ✨ Features

- 🎙️ **In‑browser recording**  
  Tap the mic and speak naturally – no manual file uploads.

- 🧠 **AI transcription (Whisper)**  
  Converts your speech into text with timestamps for deeper analysis.

- 🎯 **Speech analytics**  
  - Pace (words per minute)  
  - Pause ratio (how much of the time you’re silent)  
  - Pitch estimate  
  - Pronunciation & confidence scores

- ✂️ **Enhanced voice output**  
  Generates a clearer, normalized version of your own voice, with pacing adjusted into a comfortable range.

- 💬 **Teacher‑style coaching feedback**  
  Fluentra gives:
  - A spoken summary via text‑to‑speech  
  - A detailed written report on your strengths and weaknesses  
  - Concrete tips to improve confidence, clarity, and flow

- 📊 **Compact visual dashboard**  
  Single‑page layout with:
  - Overall score  
  - Confidence %  
  - Pronunciation %  
  - Pace (WPM)  
  - A slim bar chart for quick comparison of all metrics

---

## 🧱 Tech Stack

- **App framework**: Streamlit (single‑page UI)
- **ASR (Transcription)**: OpenAI Whisper (base model)
- **Audio processing**:
  - `pydub` for slicing, normalization, and exporting
  - `noisereduce` + `soundfile` for basic denoising
  - `librosa` for prosody features (pitch, pace, pauses)
- **TTS feedback**: `gTTS` (Google Text‑to‑Speech)
- **Recording widget**: `audio-recorder-streamlit`
- **Visualization**: `matplotlib` bar chart

---

## 🚀 Quickstart (Run Locally)

1. Clone the repository
git clone https://github.com/YOUR_USERNAME/FluentraAI.git
cd FluentraAI

2. (Optional) Create & activate a virtual environment
python -m venv venv

On Windows:
venv\Scripts\activate

On macOS / Linux:
source venv/bin/activate

3. Install dependencies
pip install -r requirements.txt

4. Run the app
streamlit run app.py

text

Then open the URL printed in the terminal (usually `http://localhost:8501`).

---

## 🌐 Deployment

Fluentra AI is designed to be easy to deploy on Streamlit Community Cloud:

1. Push `app.py`, `requirements.txt`, `.streamlit/config.toml`, and (optionally) `packages.txt` to GitHub.  
2. Create a new Streamlit app from that repository.  
3. The app runs fully in the browser with no extra configuration.

Typical extra system dependency: **ffmpeg** for audio processing.

---

## 🧬 How It Works

1. **Record**  
   The browser records raw audio using the recorder component and sends bytes to the backend.

2. **Preprocess**  
   - Convert to mono 16 kHz WAV  
   - Normalize volume  
   - Optionally trim leading/trailing silence

3. **Transcribe & analyze**  
   - Whisper produces text + segments  
   - Librosa computes:
     - Total duration  
     - Words per minute  
     - Pause ratio from low‑energy segments  
     - Approximate pitch

4. **Score**  
   - Pronunciation score combines:
     - Whisper confidence  
     - Stability of segment durations  
   - A personalized confidence score blends:
     - Model confidence  
     - Pace range  
     - Pause ratio  
     - Pronunciation quality

5. **Enhance voice**  
   - Load the original audio  
   - Apply safe normalization and resampling  
   - Adjust speaking pace within a gentle range (when enabled)  
   - Export a clean WAV for playback in the UI

6. **Coach & visualize**  
   - Generate natural‑sounding feedback text tailored to the measured metrics  
   - Convert this feedback into speech with gTTS  
   - Display metrics and a minimal bar chart to help users quickly understand where to improve

---

## 🧪 Usage

1. Open the app.  
2. Press **“🎙️ Click to speak”** and talk for 20–60 seconds.  
3. Wait while Fluentra:
   - Processes the audio  
   - Shows your scores  
   - Plays back feedback and enhanced audio  
4. Repeat recordings to see how your scores and voice change.

---

## 🛠 Configuration Notes

- Recommended **Python**: 3.11  
- Streamlit version pinned for compatibility with the recorder component.  
- `ffmpeg` must be available on the system:
  - On Debian/Ubuntu:
    ```
    sudo apt-get update && sudo apt-get install ffmpeg
    ```
  - On some cloud platforms, this is done via a `packages.txt` file containing:
    ```
    ffmpeg
    ```

---

## 🎯 Who Is It For?

- Students preparing for presentations, vivas, or interviews  
- Professionals who want feedback on clarity and confidence  
- Non‑native speakers practicing spoken English  
- Anyone who wants a low‑pressure AI “coach” instead of a strict exam‑style evaluator

Fluentra focuses on **helpful coaching**, not just scoring.

---

## 🧭 Roadmap & Ideas

- Multi‑language speech analysis  
- Better filler detection and smoother crossfades  
- Session history so users can track improvement over time  
- Exportable “Speech Report” as PDF  
- Multiple coaching modes:
  - “Casual conversation”
  - “Interview”
  - “Presentation / Public Speaking”

Contributions and feature suggestions are welcome.

---

## 🤝 Contributing

1. Fork the repository.  
2. Create a feature branch:  
git checkout -b feature/your-feature-name

text
3. Commit your changes and push.  
4. Open a pull request describing:
- What you changed  
- How to test it  

---

## 💌 Credits & Contact

Fluentra AI was created as a showcase project in Data Science and AI, focusing on practical speech coaching and audio processing.

If you’re a recruiter, collaborator, or mentor:

- You can review the code in this repository.  
- You can try the live demo (if deployed) from the link in this README.  
- You’re welcome to reach out with feedback or opportunities.

> “Every time you speak, Fluentra listens, learns your style, and helps you come back a little more confident than before.”
