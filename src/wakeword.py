"""Wake word gate for Micro ("Hey Micro"), built on openWakeWord.

If the model is missing or cannot load, the gate disables itself and
Micro behaves as before (always listening).
"""
import os
import re
import time

import numpy as np

WAKE_DIR = os.path.join("models", "wakeword")
FRAME = 1280  # 80 ms at 16 kHz


class WakeWordGate:
    def __init__(self):
        self.model_path = os.getenv("MICRO_WAKE_MODEL", os.path.join(WAKE_DIR, "hey_micro.onnx"))
        self.threshold = float(os.getenv("MICRO_WAKE_THRESHOLD", "0.5"))
        self.timeout = float(os.getenv("MICRO_WAKE_TIMEOUT", "8"))
        self.enabled = False
        self.awake = False
        self.model = None
        self._deadline = 0.0
        self._buffer = np.array([], dtype=np.float32)

        if os.getenv("MICRO_WAKE", "1") == "0":
            print("💤 [Wake] Disabled by MICRO_WAKE=0. Always listening.")
            return

        melspec = os.path.join(WAKE_DIR, "melspectrogram.onnx")
        embedding = os.path.join(WAKE_DIR, "embedding_model.onnx")
        missing = [p for p in (self.model_path, melspec, embedding) if not os.path.exists(p)]
        if missing:
            print(f"⚠️ [Wake] Missing {', '.join(missing)}. Always listening.")
            return

        try:
            from openwakeword.model import Model
            self.model = Model(
                wakeword_models=[self.model_path],
                inference_framework="onnx",
                melspec_model_path=melspec,
                embedding_model_path=embedding,
            )
            self.enabled = True
            print(f"✅ [Wake] Ready: {self.model_path} (threshold {self.threshold})")
        except Exception as e:
            print(f"⚠️ [Wake] Could not load ({e}). Always listening.")

    def detect(self, chunk):
        """Feed one float32 mic chunk. Returns True when the wake word is heard."""
        self._buffer = np.concatenate((self._buffer, chunk.flatten()))
        while len(self._buffer) >= FRAME:
            frame, self._buffer = self._buffer[:FRAME], self._buffer[FRAME:]
            pcm = (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16)
            score = max(self.model.predict(pcm).values())
            if score >= self.threshold:
                print(f"\n🔔 [Wake] Detected (score {score:.2f})")
                return True
        return False

    def wake(self):
        self.awake = True
        self._deadline = time.monotonic() + self.timeout

    def sleep(self):
        """Go back to standby and forget old audio."""
        self.awake = False
        self._buffer = np.array([], dtype=np.float32)
        if self.model is not None:
            self.model.reset()

    def expired(self, speech_active):
        """True if awake but nobody has spoken for `timeout` seconds."""
        if speech_active:
            self._deadline = time.monotonic() + self.timeout
        return self.awake and time.monotonic() > self._deadline

    @staticmethod
    def strip_phrase(text):
        """Remove a leading 'Hey Micro' that slipped into the transcript."""
        return re.sub(r"^\s*(?:hey|hay|hi)\W*micro\b\W*", "", text, flags=re.IGNORECASE).strip()
