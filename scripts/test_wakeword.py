"""Interactive wake word tester for Micro.

- Say "Hey Micro" -> prints & speaks "Yes sir, I am working."
- Say any other speech -> prints & speaks "Not recognized."
- Shows live wake score, peak score, and mic RMS level for easy tuning.

Keep LiveDemo.py standby behavior unchanged. Press Ctrl+C to stop.
"""
import io
import os
import sys
import time
import wave

import numpy as np
import sounddevice as sd
import torch
from piper.voice import PiperVoice

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.wakeword import WakeWordGate

SAMPLE_RATE = 16000
VAD_CHUNK = 512  # Silero VAD requires 512 samples at 16 kHz
SILENCE_END_SAMPLES = int(SAMPLE_RATE * 0.6)  # 600 ms silence ends an utterance
MIN_SPEECH_SAMPLES = int(SAMPLE_RATE * 0.3)   # ignore brief clicks/bumps
VAD_THRESHOLD = 0.55

PATH_PIPER = os.path.join("models", "piper", "en_US-lessac-medium.onnx")
SILERO_LOCAL = os.path.join(torch.hub.get_dir(), "snakers4_silero-vad_master")

REPLY_OK = "Yes sir, I am working."
REPLY_NO = "Not recognized."


def select_windows_audio():
    if sys.platform == "win32":
        for api in sd.query_hostapis():
            if "MME" in api["name"] or "DirectSound" in api["name"]:
                sd.default.device = (api["default_input_device"], api["default_output_device"])
                print(f"🔧 [Audio] Using host API: {api['name']}")
                return


def load_silero_vad():
    if os.path.isdir(SILERO_LOCAL):
        model, _ = torch.hub.load(
            repo_or_dir=SILERO_LOCAL,
            model="silero_vad",
            source="local",
            force_reload=False,
        )
    else:
        model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
    return model


def synth_clip(voice, text):
    """Pre-synthesize a reply into a float32 numpy array + sample rate."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf)
    buf.seek(0)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr


def speak(text, audio, sr):
    print(f"\n🔊 Micro: {text}")
    sd.play(audio, sr)
    sd.wait()
    time.sleep(0.25)  # let room echo settle before listening again


def main():
    select_windows_audio()

    gate = WakeWordGate()
    assert gate.enabled, "Wake model not loaded (see the message above)"

    print("🧠 [Init] Loading Silero VAD...")
    vad = load_silero_vad()

    print(f"🗣️ [Init] Loading Piper TTS ({PATH_PIPER})...")
    voice = PiperVoice.load(PATH_PIPER)
    clip_ok, sr_ok = synth_clip(voice, REPLY_OK)
    clip_no, sr_no = synth_clip(voice, REPLY_NO)

    dev = sd.query_devices(kind="input")
    print(f"🎤 Using input: {dev['name']} (max_in={dev['max_input_channels']})")
    print("Ready! Say 'Hey Micro' (or any other word). Press Ctrl+C to stop.\n")

    peak_score = 0.0

    try:
        while True:
            # Fresh state per utterance; closing InputStream during speak() avoids echo
            gate.sleep()
            vad.reset_states()
            speech_active = False
            speech_samples = 0
            silence_samples = 0
            wake_hit = False
            best_utt_score = 0.0
            last_score = 0.0

            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=VAD_CHUNK,
            ) as mic:
                while True:
                    chunk, _ = mic.read(VAD_CHUNK)
                    flat = chunk.flatten()
                    rms = float(np.sqrt(np.mean(flat * flat)))

                    # 1. Wake word score (buffered inside gate to 1280-sample frames)
                    gate._buffer = np.concatenate((gate._buffer, flat))
                    while len(gate._buffer) >= 1280:
                        frame, gate._buffer = gate._buffer[:1280], gate._buffer[1280:]
                        pcm = (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16)
                        s = float(max(gate.model.predict(pcm).values()))
                        last_score = s
                        if s > peak_score:
                            peak_score = s
                        if s > best_utt_score:
                            best_utt_score = s
                        if s >= gate.threshold:
                            wake_hit = True
                            # Count as active speech even if VAD lagged slightly
                            if not speech_active:
                                speech_active = True
                                speech_samples = max(speech_samples, MIN_SPEECH_SAMPLES)
                            silence_samples = 0

                    # 2. Silero VAD speech endpointing
                    with torch.no_grad():
                        speech_prob = vad(torch.from_numpy(flat), SAMPLE_RATE).item()

                    if speech_prob > VAD_THRESHOLD:
                        speech_active = True
                        speech_samples += VAD_CHUNK
                        silence_samples = 0
                    elif speech_active:
                        silence_samples += VAD_CHUNK

                    print(
                        f"\rscore {last_score:.3f} | max {peak_score:.3f} | mic {rms:.4f} | vad {speech_prob:.2f} "
                        f"{'#' * int(last_score * 20):<20}",
                        end="",
                        flush=True,
                    )

                    # 3. Utterance finished -> respond aloud & restart listening
                    if speech_active and silence_samples >= SILENCE_END_SAMPLES:
                        if wake_hit:
                            print(f"\n✅ Wake word matched (utterance max={best_utt_score:.3f})")
                            reply = (REPLY_OK, clip_ok, sr_ok)
                            break
                        elif speech_samples >= MIN_SPEECH_SAMPLES:
                            print(f"\n❌ Speech ended without wake word (utterance max={best_utt_score:.3f})")
                            reply = (REPLY_NO, clip_no, sr_no)
                            break
                        else:
                            # Short noise/click — reset without speaking
                            speech_active = False
                            speech_samples = 0
                            silence_samples = 0
                            best_utt_score = 0.0
                            vad.reset_states()

            speak(*reply)

    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
