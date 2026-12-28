import os
import sys
import subprocess

# ==========================================
# SELF-BOOTSTRAP (run directly from anywhere)
# ==========================================
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(_BASE_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

_ALL_MODELS_LOCAL = (
    os.path.exists(os.path.join(_BASE_DIR, "models", "moonshine-tiny", "model.safetensors"))
    and os.path.exists(os.path.join(_BASE_DIR, "Qwen2.5-1.5B-Instruct-int4-ov", "openvino_model.xml"))
)
if _ALL_MODELS_LOCAL:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONUTF8", "1")

if __name__ == "__main__" and os.environ.get("_MICRO_BOOTSTRAPPED") != "1":
    _venv_dir = os.path.join(_BASE_DIR, "Demo")
    _venv_py = os.path.join(_venv_dir, "Scripts", "python.exe") if sys.platform == "win32" else os.path.join(_venv_dir, "bin", "python")
    _in_target_venv = os.path.normcase(os.path.abspath(sys.prefix)) == os.path.normcase(os.path.abspath(_venv_dir))
    _need_utf8 = sys.platform == "win32" and getattr(sys.flags, "utf8_mode", 0) != 1

    if os.path.isfile(_venv_py) and (not _in_target_venv or _need_utf8):
        _env = os.environ.copy()
        _env["_MICRO_BOOTSTRAPPED"] = "1"
        _env["PYTHONUTF8"] = "1"
        if _ALL_MODELS_LOCAL:
            _env.setdefault("HF_HUB_OFFLINE", "1")
            _env.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            sys.exit(subprocess.call([_venv_py, os.path.abspath(__file__), *sys.argv[1:]], env=_env, cwd=_BASE_DIR))
        except KeyboardInterrupt:
            sys.exit(0)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import threading
import queue
import time
import re
import io
import wave
import asyncio
import sounddevice as sd
import torch
import numpy as np
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
import keyboard
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
import uvicorn
import librosa

# ==========================================
# IMPORT AI LIBRARIES
# ==========================================
import openvino_genai as ov_genai
from piper.voice import PiperVoice
from src.wakeword import WakeWordGate

if sys.platform == "win32":
    for api in sd.query_hostapis():
        # Searches for MME or DirectSound
        if "MME" in api["name"] or "DirectSound" in api["name"]:

            in_dev = api["default_input_device"]
            out_dev = api["default_output_device"]

            # We set default devices
            sd.default.device = (in_dev, out_dev)

            print(f"🔧 [Audio Fix] Forced Windows driver to: {api['name']}")
            break
# ==========================================
# 0. PATH CONFIGURATION AND PARAMETERS
# ==========================================
PATH_PIPER = "models/piper/en_US-lessac-medium.onnx"
SAMPLE_RATE_MIC = 16000
CHUNK_SIZE = 512

# Thread-safe queues
queue_audio_in = queue.Queue()  # Mic -> STT
queue_stt_to_llm = queue.Queue()  # STT -> LLM
queue_llm_to_tts = queue.Queue()  # LLM -> TTS
queue_audio_out = queue.Queue()  # TTS -> Speakers
queue_ui = queue.Queue()

stop_event = threading.Event()
ai_is_speaking = threading.Event()
llm_is_generating = threading.Event()
shutdown_event = threading.Event()
interrupt_event = threading.Event()
pause_event = threading.Event()

def flush_queue(q):
    """Empties a queue completely without blocking."""
    while not q.empty():
        try:
            q.get_nowait()
        except queue.Empty:
            break


def trigger_interrupt():
    """Callback attached to the hotkey."""
    if ai_is_speaking.is_set():
        print("\n🛑 [INTERRUPT] User interrupted the AI. Stopping generation...")
        interrupt_event.set()

# Attach the hotkey (e.g., Spacebar or Esc)
keyboard.add_hotkey('space', trigger_interrupt)

# ==========================================
# 1. MODEL CLASSES (WRAPPERS)
# ==========================================
class STTModuleMoonshine:
    def __init__(self, model_id="models/moonshine-tiny"):
        use_local = os.path.exists(os.path.join(model_id, "model.safetensors"))
        resolved_id = model_id if use_local else "UsefulSensors/moonshine-tiny"
        print(f"\n🎤 [Init] Initializing Moonshine ({resolved_id}) with VAD & Streaming...")

        self.processor = AutoProcessor.from_pretrained(
            resolved_id,
            trust_remote_code=True,
            local_files_only=use_local,
        )

        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            resolved_id,
            trust_remote_code=True,
            local_files_only=use_local,
        )

        self.device = "cpu"
        self.torch_dtype = torch.float32

        self.model.to(self.device).to(self.torch_dtype)
        self.model.eval()

        # --- SILERO VAD INITIALIZATION ---
        print("🧠 [Init] Loading Silero VAD...")
        silero_local = os.path.join(torch.hub.get_dir(), "snakers4_silero-vad_master")
        if os.path.isdir(silero_local):
            self.vad_model, _ = torch.hub.load(
                repo_or_dir=silero_local,
                model="silero_vad",
                source="local",
                force_reload=False,
            )
        else:
            self.vad_model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
        self.vad_threshold = 0.6  # Voice confidence threshold

        # --- STATE VARIABLES (Sliding Window) ---
        self.audio_buffer = np.array([], dtype=np.float32)
        self.speech_active = False
        self.silence_samples = 0
        self.last_partial_samples = 0

        print(f"✅ Moonshine STT ready on {self.device}!")

    def _run_inference(self, audio_array):
        """Isolated helper function to run inference on an audio chunk."""
        inputs = self.processor(audio_array, sampling_rate=16000, return_tensors="pt")
        inputs = inputs.to(self.device, self.torch_dtype)
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs)
            text = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        return text.strip()

    def process_audio(self, audio_chunk, sample_rate=16000):
        # Ensure the chunk is exactly 512 samples (required by Silero)
        tensor_chunk = torch.from_numpy(audio_chunk.flatten())
        if len(tensor_chunk) != 512:
            return "", False

        # 1. NEURAL VAD CHECK
        with torch.no_grad():
            speech_prob = self.vad_model(tensor_chunk, sample_rate).item()

        # 2. SLIDING WINDOW LOGIC AND ENDPOINTING
        if speech_prob > self.vad_threshold:
            # THE USER IS SPEAKING
            self.speech_active = True
            self.silence_samples = 0
            self.audio_buffer = np.concatenate((self.audio_buffer, audio_chunk.flatten()))

            # --- PARTIAL INFERENCE (Every 1 second of accumulated audio) ---
            samples_since_last_partial = len(self.audio_buffer) - self.last_partial_samples
            if samples_since_last_partial >= sample_rate * 1.0:  # 1.0 = 1 second interval
                partial_text = self._run_inference(self.audio_buffer)

                # Dynamic print on the same line (streaming effect)
                print(f"\r\033[90m[Streaming]: {partial_text}\033[0m", end="", flush=True)
                queue_ui.put({"type": "stt_partial", "text": partial_text})
                self.last_partial_samples = len(self.audio_buffer)

        else:
            # SILENCE
            if self.speech_active:
                self.silence_samples += len(audio_chunk)
                self.audio_buffer = np.concatenate((self.audio_buffer, audio_chunk.flatten()))

                # --- ENDPOINTING (Cut at 600ms) ---
                # If silence exceeds 0.6 seconds (9600 samples), the sentence is finished!
                if self.silence_samples > sample_rate * 0.6:

                    # Clears the grey streaming line from the console
                    print("\r" + " " * 80 + "\r", end="", flush=True)

                    if len(self.audio_buffer) > sample_rate * 0.5:  # Ignore coughs/short noises < 0.5s
                        t0_stt = time.perf_counter()

                        final_text = self._run_inference(self.audio_buffer)

                        t1_stt = time.perf_counter()
                        print(f"⏱️ [BENCHMARK] 🎤 STT Final inference in {t1_stt - t0_stt:.3f}s")
                        queue_ui.put({"type": "metric", "key": "stt", "value": f"{t1_stt - t0_stt:.2f}s"})
                        queue_ui.put({"type": "user_msg", "text": final_text})

                        self.reset_buffer()
                        return final_text, True
                    else:
                        self.reset_buffer()
                        return "", False

        return "", False

    def reset_buffer(self):
        self.audio_buffer = np.array([], dtype=np.float32)
        self.silence_samples = 0
        self.speech_active = False
        self.last_partial_samples = 0


class LLMModuleQwenNPU:
    def __init__(self, model_id="OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov", device="CPU"):
        print(f"\n🧠 [Init] Qwen 2.5 on {device}...")
        self.local_model_path = "Qwen2.5-1.5B-Instruct-int4-ov"
       
        self.pipe = ov_genai.LLMPipeline(self.local_model_path, device)

        # Initialize persistent memory
        self.memory = PersistentMemory("Knowledge.txt")
        self.short_term_memory = []
        self.max_short_term = 3
        print(f"✅ Qwen ready. Persistent memory loaded: {len(self.memory.facts)} known facts.")

    def extract_key_facts(self, user_text, assistant_text):
        """Extracts personal facts only from the user's text to avoid hallucinations."""

        if len(user_text.strip()) < 8:
            return

        extraction_prompt = (
            "<|im_start|>system\n"
            "You are a personal data extractor. Your task is to read the user's sentence and determine if it reveals personal details (for example name, family, preferences, location, profession).\n"
            "RULES:\n"
            "- If it is a personal fact, write it in short in the third person (e.g., 'The user loves pizza').\n"
            "- If the user asks a question, gives a command, or talks about general facts (history, geography, AI, science, technology), you must reply EXACTLY with the word 'NONE'.\n"
            "Write down just the really short, concise and precise information.\n"
            "EXAMPLES:\n"
            "User: 'My name is Lorenzo' -> The user's name is Lorenzo\n"
            "User: 'What is the capital of France?' -> NONE\n"
            "User: 'I ate sushi today and I liked it' -> The user loves sushi\n"
            "User: 'Explain how an engine works' -> NONE<|im_end|>\n"
            f"<|im_start|>user\nUser: '{user_text}'<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        # Generate the fact
        config = self.pipe.get_generation_config()
        config.max_new_tokens = 20
        config.do_sample = False
        res = self.pipe.generate(extraction_prompt, config)
        fact = str(res).strip()

        if "NONE" not in fact.upper() and len(fact) > 2:
            if self.memory.add_fact(fact):
                print(f"💾 [MEMORY] New personal fact saved: {fact}")
            else:
                print(f"♻️ [MEMORY] Fact already known, discarded: {fact}")

    def generate_stream(self, text):
        # Retrieve facts from the txt file
        facts_block = self.memory.get_context_string()

        # System prompt with persistent facts
        prompt = f"<|im_start|>system\nYour name is Micro. You're a short, concise and precise assistant, specifically designed to help people that can only hear your answers. Always answer in English, no matter the language of the input. Keep in mind this important infos about the user:{facts_block}<|im_end|>\n"

        # Add short-term history
        for msg in self.short_term_memory:
            prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"

        prompt += f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"

        config = self.pipe.get_generation_config()
        config.max_new_tokens = 200
        config.do_sample = False  # Greedy decoding: deterministic, keeps Micro in English

        token_queue = queue.Queue()

        # Native OpenVINO Callback. Triggers on each new token
        def streamer_callback(subword: str) -> bool:
            token_queue.put(subword)
            return False  # Returns False to NOT interrupt generation

        # Start the blocking NPU engine in an isolated mini-thread
        def background_generation():
            self.pipe.generate(prompt, config, streamer=streamer_callback)
            token_queue.put(None)

        gen_thread = threading.Thread(target=background_generation)
        gen_thread.start()

        full_response = ""
        t0_llm = time.perf_counter()
        first_token = True

        while True:
            token = token_queue.get()
            if token is None:
                break

            if first_token:
                t1_llm = time.perf_counter()
                print(f"\n⚡ [BENCHMARK] 🧠 Qwen TTFT: First word in {t1_llm - t0_llm:.3f} seconds!")
                queue_ui.put({"type": "metric", "key": "ttft", "value": f"{t1_llm - t0_llm:.2f}s"})
                first_token = False

            full_response += token
            yield token

        # Update Hybrid Memories at the end of streaming
        self.short_term_memory.append({"role": "user", "content": text})
        self.short_term_memory.append({"role": "assistant", "content": full_response})

        self.extract_key_facts(text, full_response)

        if len(self.short_term_memory) > self.max_short_term * 2:
            self.short_term_memory = self.short_term_memory[2:]
            print("✂️ [DEBUG MEMORY] Short-term memory full: sliding forward completed.")


class TTSModulePiper:
    def __init__(self, model_path):
        self.model_path = os.path.abspath(model_path)
        print(f"🔊 [Init] Piper TTS from: {self.model_path}")
        self.voice = None
        try:
            self.voice = PiperVoice.load(self.model_path)
            print("✅ Piper ready!")
        except Exception as e:
            print(f"❌ Piper Error: {e}")

    def synthesize_to_memory(self, text):
        if self.voice is None:
            return None, None
        clean_text = re.sub(r'[*#_~`"]', '', text)
        clean_text = re.sub(r'\n+', '. ', clean_text)
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()

        # If the string does not contain AT LEAST one letter or number (e.g., it's just a ":)" or a "-"), ignore it
        if not any(char.isalnum() for char in clean_text):
            return None, None

        try:
            t0_tts = time.perf_counter()
            memory_file = io.BytesIO()
            with wave.open(memory_file, 'wb') as wav_file:
                self.voice.synthesize_wav(clean_text, wav_file)

            memory_file.seek(0)

            if memory_file.getbuffer().nbytes == 0:
                return None, None

            with wave.open(memory_file, 'rb') as wav_reader:
                raw_audio = wav_reader.readframes(wav_reader.getnframes())
                sample_rate = wav_reader.getframerate()

            audio_np = np.frombuffer(raw_audio, dtype=np.int16)

            t1_tts = time.perf_counter()
            print(
                f"⏱️ [BENCHMARK] 🔊 Piper TTS: Audio of '{clean_text[:15]}...' generated in {t1_tts - t0_tts:.3f} seconds")
            queue_ui.put({"type": "metric", "key": "tts", "value": f"{t1_tts - t0_tts:.2f}s"})

            return audio_np, sample_rate

        except Exception as e:
            # Silence the specific missing channels error
            if "channels not specified" in str(e):
                return None, None

            print(f"❌ TTS Synthesis Error: {e}")
            return None, None


class PersistentMemory:
    def __init__(self, file_path="user_facts.txt"):
        self.file_path = file_path
        self.facts = self._load_facts()

    def _load_facts(self):
        if not os.path.exists(self.file_path):
            return []
        with open(self.file_path, "r", encoding="utf-8") as f:
            # Load rows ignoring the empty ones
            return [line.strip() for line in f.readlines() if line.strip()]

    def add_fact(self, new_fact):
        # Basic redundancy check: avoid exact or very similar duplicates
        for existing_fact in self.facts:
            if new_fact.lower() in existing_fact.lower() or existing_fact.lower() in new_fact.lower():
                return False

        self.facts.append(new_fact)
        self._save_to_disk()
        return True

    def _save_to_disk(self):
        with open(self.file_path, "w", encoding="utf-8") as f:
            for fact in self.facts:
                f.write(f"{fact}\n")

    def get_context_string(self):
        if not self.facts:
            return ""
        # We return only the last 15 facts to avoid clogging the NPU
        recent_facts = self.facts[-15:]
        return "Previous knowledge about the user: " + " | ".join(recent_facts) + "."


# ==========================================
# 2. PIPELINE THREAD DEFINITION
# ==========================================

def thread_microphone():
    """Listens to the microphone and puts data into the queue continuously."""

    def callback(indata, frames, time_info, status):
        if not pause_event.is_set():
            queue_audio_in.put(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE_MIC, channels=1, dtype='float32', blocksize=CHUNK_SIZE,
                        callback=callback):
        while not stop_event.is_set():
            if pause_event.is_set():
                flush_queue(queue_audio_in)

            time.sleep(0.1)


def thread_stt_moonshine(stt_model, wake):
    print("🎤 [STT] Moonshine listening...")
    was_ai_speaking = False
    was_paused = False
    stay_awake_after_speech = False
    standby_text = "💤 Say 'Hey Micro'"
    wake_feedback = os.getenv("MICRO_WAKE_FEEDBACK", "1") != "0"

    # Standby VAD tracking for "Not recognized." feedback
    sb_speech_active = False
    sb_speech_samples = 0
    sb_silence_samples = 0
    sb_vad_threshold = 0.55
    sb_min_speech = int(SAMPLE_RATE_MIC * 0.3)
    sb_end_silence = int(SAMPLE_RATE_MIC * 0.6)

    def reset_standby_vad():
        nonlocal sb_speech_active, sb_speech_samples, sb_silence_samples
        sb_speech_active = False
        sb_speech_samples = 0
        sb_silence_samples = 0
        stt_model.vad_model.reset_states()

    def speak_wake_reply(text, stay_awake):
        nonlocal was_ai_speaking, stay_awake_after_speech
        stay_awake_after_speech = stay_awake
        ai_is_speaking.set()
        was_ai_speaking = True
        print(f"\n\033[92mAI:\033[0m {text}")
        queue_ui.put({"type": "status", "text": text})
        queue_llm_to_tts.put(text)
        queue_llm_to_tts.put("<END_OF_TURN>")

    def go_standby():
        nonlocal stay_awake_after_speech
        stay_awake_after_speech = False
        wake.sleep()
        stt_model.reset_buffer()
        reset_standby_vad()
        queue_ui.put({"type": "status", "text": standby_text})
        print(f"\n{standby_text}")

    while not stop_event.is_set():
        if pause_event.is_set():
            was_paused = True
            time.sleep(0.1)
            continue
        try:
            audio_chunk = queue_audio_in.get(timeout=1)

            # Just resumed from pause: start again from standby
            if was_paused:
                was_paused = False
                if wake.enabled:
                    go_standby()

            # Transition check: Did the AI just finish speaking at this moment?
            if was_ai_speaking and not ai_is_speaking.is_set():
                stt_model.reset_buffer()  # Throw away all useless audio
                if wake.enabled:
                    if stay_awake_after_speech:
                        stay_awake_after_speech = False
                        flush_queue(queue_audio_in)
                        reset_standby_vad()
                        wake.wake()  # fresh timeout starting after AI finishes
                        queue_ui.put({"type": "status", "text": "👂 Listening..."})
                        print("\n👂 [STT] Ready — ask your next question...")
                    else:
                        go_standby()

            was_ai_speaking = ai_is_speaking.is_set()

            if ai_is_speaking.is_set():
                stt_model.reset_buffer()
                continue

            # --- STANDBY: only the wake word detector hears the audio ---
            if wake.enabled and not wake.awake:
                if wake.detect(audio_chunk):
                    wake.wake()
                    stt_model.reset_buffer()
                    reset_standby_vad()
                    if wake_feedback:
                        speak_wake_reply("Yes sir, I am working.", stay_awake=True)
                    else:
                        queue_ui.put({"type": "status", "text": "👂 Listening..."})
                    continue

                if wake_feedback:
                    tensor_chunk = torch.from_numpy(audio_chunk.flatten())
                    if len(tensor_chunk) == 512:
                        with torch.no_grad():
                            prob = stt_model.vad_model(tensor_chunk, SAMPLE_RATE_MIC).item()
                        if prob > sb_vad_threshold:
                            sb_speech_active = True
                            sb_speech_samples += len(tensor_chunk)
                            sb_silence_samples = 0
                        elif sb_speech_active:
                            sb_silence_samples += len(tensor_chunk)

                        if sb_speech_active and sb_silence_samples >= sb_end_silence:
                            if sb_speech_samples >= sb_min_speech:
                                reset_standby_vad()
                                speak_wake_reply("Not recognized.", stay_awake=False)
                            else:
                                reset_standby_vad()
                continue

            testo_generato, is_final = stt_model.process_audio(audio_chunk, SAMPLE_RATE_MIC)

            # Woken up, but no command arrived in time
            if wake.enabled and not is_final and wake.expired(stt_model.speech_active):
                go_standby()
                continue

            if is_final and testo_generato.strip() != "":
                testo_pulito = testo_generato.strip()
                if wake.enabled:
                    testo_pulito = wake.strip_phrase(testo_pulito)

                # anti-hallucination filter
                if testo_pulito.lower() in ["thank you.", "thank you", "subtitles by amara.org",
                                            "thanks for watching."] or "♪" in testo_pulito:
                    stt_model.reset_buffer()
                    continue
                if len(testo_pulito) < 3 or testo_pulito.lower() in ["oh", "ah", "i", "yeah", "um","you"]:
                    print(f"🤫 [STT Filter] Ignore noise: '{testo_pulito}'")
                    queue_ui.put({"type": "status", "text": "Listening..."})
                    continue

                print(f"\033[94mYou:\033[0m {testo_pulito}")
                if wake.enabled:
                    # Stay in conversation mode after the answer; go standby only on timeout/pause
                    stay_awake_after_speech = True
                    ai_is_speaking.set()
                    was_ai_speaking = True
                    wake.wake()
                queue_stt_to_llm.put(testo_pulito)

        except queue.Empty:
            continue


def thread_llm_qwen(llm_model):
    """Manages smooth screen printing and groups full sentences for TTS."""
    while not stop_event.is_set():
        try:
            user_text = queue_stt_to_llm.get(timeout=1)

            text_lower = user_text.lower()
            if "thanks" in text_lower and "bye" in text_lower:
                shutdown_event.set()

            ai_is_speaking.set()
            llm_is_generating.set()

            buffer_tts = ""
            sys.stdout.write("\033[92mAI:\033[0m ")
            sys.stdout.flush()

            for token_text in llm_model.generate_stream(user_text):

                # ====================================================
                # 🛑 1. INTERRUPTION CONTROL (BARGE-IN)
                # ====================================================
                if interrupt_event.is_set():
                    break

                sys.stdout.write(token_text)
                sys.stdout.flush()
                queue_ui.put({"type": "llm_token", "text": token_text})

                buffer_tts += token_text

                # Divide only on strong punctuation
                if any(p in token_text for p in [".", "!", "?"]):
                    chunk_to_speak = buffer_tts.strip()

                    if len(chunk_to_speak) > 10:
                        queue_llm_to_tts.put(chunk_to_speak)
                        buffer_tts = ""

            # ====================================================
            # 🛑 2. POST-CYCLE CLEAN
            # ====================================================

            if interrupt_event.is_set():
                print("\n\033[90m[LLM] Generation aborted by user.\033[0m")
                queue_llm_to_tts.put("<END_OF_TURN>")  # Notice TTS to stop waiting
                llm_is_generating.clear()
                continue

            if len(buffer_tts.strip()) > 0:

                queue_llm_to_tts.put(buffer_tts.strip())

            # End of turn signal: crucial to unlock the audio player
            queue_llm_to_tts.put("<END_OF_TURN>")

            print()
            llm_is_generating.clear()

        except queue.Empty:
            continue


def thread_tts_piper(tts_model):
    """Generates audio silently in the background."""
    while not stop_event.is_set():
        try:
            text_chunk = queue_llm_to_tts.get(timeout=1)
            if interrupt_event.is_set():
                continue

            # --- END OF TURN SIGNAL MANAGEMENT ---
            if text_chunk == "<END_OF_TURN>":
                if not interrupt_event.is_set():
                    queue_audio_out.put("<END_OF_TURN>")
                continue

            # Normal synthesis
            audio_data, sample_rate = tts_model.synthesize_to_memory(text_chunk)

            if audio_data is not None and not interrupt_event.is_set():
                queue_audio_out.put((audio_data, sample_rate))

        except queue.Empty:
            continue


def thread_audio_player():
    """Plays the audio seamlessly and handles clean turn-taking."""
    global is_file_mode, file_audio_buffer
    # Open the stream at 22050 (Piper standard)
    # dtype='int16' because Piper usually returns 16-bit audio
    stream = sd.RawOutputStream(samplerate=22050, channels=1, dtype='int16')
    stream.start()

    while not stop_event.is_set():
        # ====================================================
        # 🛑 1. INTERRUPTION CONTROL
        # ====================================================
        if interrupt_event.is_set():
            # Flush all queues
            flush_queue(queue_stt_to_llm)
            flush_queue(queue_llm_to_tts)
            time.sleep(0.3)
            flush_queue(queue_audio_out)
            flush_queue(queue_audio_in)

            ai_is_speaking.clear()
            llm_is_generating.clear()
            interrupt_event.clear()
            new_status = "⏸️ System paused" if pause_event.is_set() else "Listening..."
            queue_ui.put({"type": "status", "text": new_status})

            print("\n" + "-" * 40 + "\n🛑 [INTERRUPT] Speaker off! \n🎤 [STT] Moonshine listening...")
            continue

        # ====================================================
        # 🔊 2. SPEAKER PHASE
        # ====================================================

        try:
            packet = queue_audio_out.get(timeout=0.1)

            # 1. END OF TURN MANAGEMENT (String)
            if isinstance(packet, str) and packet == "<END_OF_TURN>":
                if queue_llm_to_tts.empty() and queue_audio_out.empty() and not llm_is_generating.is_set():

                    if is_file_mode:
                        print("\n💾 [FILE] Saving answer in output.wav...")
                        with wave.open("output.wav", "wb") as wav_file:
                            wav_file.setnchannels(1)
                            wav_file.setsampwidth(2) 
                            wav_file.setframerate(22050)  
                            wav_file.writeframes(file_audio_buffer)
    
                        queue_ui.put({"type": "file_ready", "url": "/download_audio"})
    
                        is_file_mode = False
                        file_audio_buffer = bytearray()
    
                        pause_event.clear()
                        queue_ui.put({"type": "status", "text": "Listening..."})
                        continue

                    if shutdown_event.is_set():
                        queue_ui.put({"type": "shutdown", "text": "Bye bye! 👋"})
                        time.sleep(0.5)

                        shutdown_server()
                        break

                    # Empty the microphone to avoid echo
                    flush_queue(queue_audio_in)

                    ai_is_speaking.clear()
                    new_status = "⏸️ System paused" if pause_event.is_set() else "Listening..."
                    queue_ui.put({"type": "status", "text": new_status})
                    print("\n" + "-" * 40 + "\n🎤 [STT] Moonshine listening...")
                continue

            # 2. UNPACKING AND PLAYBACK (Audio)
            if isinstance(packet, tuple):
                audio_to_play = packet[0]
                
                if is_file_mode:
                    file_audio_buffer.extend(audio_to_play.tobytes())

                else:
                    chunk_size = 2048

                    for i in range(0, len(audio_to_play), chunk_size):
                        if interrupt_event.is_set():
                            break
                        
                        stream.write(audio_to_play[i:i + chunk_size])

        except queue.Empty:
            continue

    stream.stop()
    stream.close()


# ==========================================
# 3. STARTUP
# ==========================================
is_file_mode = False
file_audio_buffer = bytearray()

app = FastAPI()

uvicorn_server = None


def shutdown_server():
    """Gracefully stops the assistant and the web server."""
    print("\n🛑 [SYSTEM] Shutting down Micro. Goodbye!")
    shutdown_event.set()
    stop_event.set()
    if uvicorn_server is not None:
        uvicorn_server.should_exit = True

stt_global = None


@app.post("/upload_audio")
async def upload_audio_endpoint(file: UploadFile = File(...)):
    global is_file_mode, file_audio_buffer, stt_global

    print(f"\n📂 [FILE] File audio recieved: {file.filename}")

    # Pause the microphone
    pause_event.set()
    queue_ui.put({"type": "status", "text": "⚙️ Elaborating file..."})

    # Temporally save the audio on disk
    safe_name = os.path.basename(file.filename or "upload.wav")
    temp_path = f"temp_{safe_name}"
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    audio_data, _ = librosa.load(temp_path, sr=16000, mono=True)
    os.remove(temp_path) 

    # Extract the text
    if stt_global is None:
        return {"status": "error", "message": "STT model not initialized"}
    extracted_text = stt_global._run_inference(audio_data)
    print(f"\033[94mYou (File):\033[0m {extracted_text}")

    # Prepare the system to catch the answer
    is_file_mode = True
    file_audio_buffer = bytearray()

    # Send the text to the UI
    queue_ui.put({"type": "user_msg", "text": extracted_text})
    queue_stt_to_llm.put(extracted_text)

    return {"status": "ok", "text": extracted_text}


@app.get("/download_audio")
async def download_audio():
    # When UI requests it, downloads generated file
    return FileResponse("output.wav", media_type="audio/wav", filename="Answer_Micro.wav")
    
@app.get("/")
async def get_app():
    with open(os.path.join("src", "web", "App.html"), "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

# WebSocket tunnel
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("🟢 [WebSocket] Connection established with browser!")

    # Task for Pause button
    async def receive_messages():
        try:
            while True:
                data = await websocket.receive_json()
                print(f"📩 [WebSocket] Recieved message from web: {data}")
                action = data.get("action")

                if action == "toggle_pause":
                    if pause_event.is_set():
                        print("▶️ [SYSTEM] No more pause. Back to listening")
                        pause_event.clear()
                        queue_ui.put({"type": "status", "text": "Listening..."})
                    else:
                        print("⏸️ [SYSTEM] Paused!")
                        pause_event.set()
                        flush_queue(queue_audio_in)
                        queue_ui.put({"type": "status", "text": "⏸️ System paused"})
                elif action == "stop_generating":
                    print("🛑 [GUI] Stop requested by user.")
                    interrupt_event.set()

                    # Forced shutdown
                elif action == "shutdown":
                    print("\n🔌 [GUI] Shutdown requested by user.")
                    shutdown_server()
        except Exception as e:
            print(f"⚠️ [WebSocket Error] Disconnected or Error: {e}")

    asyncio.create_task(receive_messages())

    try:
        while True:
            if not queue_ui.empty():
                msg = queue_ui.get_nowait()
                await websocket.send_json(msg)
            await asyncio.sleep(0.01)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    print("=== INITIALIZING EDGE AI PIPELINE ===")

    # Initialize AI models
    stt_global = STTModuleMoonshine()
    llm = LLMModuleQwenNPU()
    tts = TTSModulePiper(PATH_PIPER)

    wake_gate = WakeWordGate()

    print("\n=== STARTING DEMO OFFLINE ===")

    # Create threads
    t_mic = threading.Thread(target=thread_microphone)
    t_stt = threading.Thread(target=thread_stt_moonshine, args=(stt_global, wake_gate))
    t_llm = threading.Thread(target=thread_llm_qwen, args=(llm,))
    t_tts = threading.Thread(target=thread_tts_piper, args=(tts,))
    t_play = threading.Thread(target=thread_audio_player)

    t_mic.start()
    t_stt.start()
    t_llm.start()
    t_tts.start()
    t_play.start()

    # --- MICRO'S INITIAL GREETING ---
    ai_is_speaking.set()
    greetings = "Hi! I'm Micro, how can I assist you today? 😊"
    print(f"\n\033[92mAI:\033[0m {greetings}")
    greetings_clean = re.sub(r'[\U00010000-\U0010ffff]', '', greetings)
    queue_llm_to_tts.put(greetings_clean)
    queue_llm_to_tts.put("<END_OF_TURN>")
    # -----------------------------------

    # --- LIFECYCLE AND HYBRID SHUTDOWN ---
    try:
        print("\n🌐 Web Server on http://localhost:8000")
        print("Press Ctrl+C to shutdown server and program.\n")

        uvicorn_server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8000, log_level="warning"))
        uvicorn_server.run()

    except KeyboardInterrupt:
        print("\n🛑 [SYSTEM] Manual interruption (Ctrl+C). Emergency shutdown...")

    finally:
        # When Uvicorn shuts down, the code restarts here to close everything safely
        stop_event.set()

        print("⏳ [SYSTEM] Disconnecting microphone and speakers...")

        t_mic.join(timeout=1)
        t_stt.join(timeout=1)
        t_llm.join(timeout=1)
        t_tts.join(timeout=1)
        t_play.join(timeout=1)

        print("=== PROGRAM TERMINATED SUCCESSFULLY ===")
        sys.exit(0)
