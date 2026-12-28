"""TTFA benchmark: full-response synthesis vs punctuation-chunked synthesis.

Time-To-First-Audio is what the user waits before hearing Micro speak.
The "punctuation" mode mirrors the chunker in LiveDemo.py: each sentence
(ending in . ! ?) is synthesized as soon as it is complete, so the first
chunk reaches the speaker much earlier than the full response would.

Requires the Piper voice downloaded by scripts/setup_models.py.
Run:  python scripts/Benchmark.py
"""
import io
import os
import re
import statistics
import time
import wave

import matplotlib.pyplot as plt
import pandas as pd
from piper.voice import PiperVoice

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO_ROOT)

PATH_PIPER = "models/piper/en_US-lessac-medium.onnx"

# Short, realistic assistant replies — kept offline (no dataset download).
TEST_SENTENCES = [
    "Sure! I can help with that. Let me think about it for a moment.",
    "The weather looks nice today, so a walk in the park sounds great.",
    "Piper runs entirely on your machine. No cloud is involved at all.",
    "Here are three ideas: read a book, call a friend, or cook something new.",
    "That is a really interesting question. I would start with the basics first.",
]

PUNCT_RE = re.compile(r"(?<=[.!?])\s+")


def synth_to_memory(voice, text):
    """Synthesize text into a WAV buffer, like TTSModulePiper.synthesize_to_memory."""
    memory_file = io.BytesIO()
    with wave.open(memory_file, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    memory_file.seek(0)
    return memory_file.getbuffer().nbytes


def run_test(voice, sentences, mode="full_response"):
    """Return TTFA (seconds) for each sentence under the given mode."""
    times = []
    for text in sentences:
        t0 = time.perf_counter()
        if mode == "full_response":
            synth_to_memory(voice, text)
        elif mode == "punctuation":
            chunks = PUNCT_RE.split(text.strip())
            synth_to_memory(voice, chunks[0])  # first chunk = first audio
        else:
            raise ValueError(f"unknown mode: {mode}")
        times.append(time.perf_counter() - t0)
    return times


def main():
    if not os.path.exists(PATH_PIPER):
        print(f"❌ Piper voice not found at {PATH_PIPER}")
        print("   Run `python scripts/setup_models.py` first.")
        return 1

    print("Initializing test environment...")
    voice = PiperVoice.load(PATH_PIPER)

    times_full = run_test(voice, TEST_SENTENCES, mode="full_response")
    times_punct = run_test(voice, TEST_SENTENCES, mode="punctuation")

    df = pd.DataFrame({
        "Full Response (No Chunking)": times_full,
        "Punctuation Chunker": times_punct,
    })

    # SAVE DATA TO DISK
    df.to_csv("benchmark_ttfa_punctuation.csv", index=False)
    print("💾 Raw data saved to benchmark_ttfa_punctuation.csv")

    # Calculate Statistics
    print("\n📊 === BENCHMARK RESULTS (TTFA in Seconds) === 📊")
    print(df.describe().loc[['mean', 'std', 'min', 'max']])
    speedup = statistics.mean(times_full) / statistics.mean(times_punct)
    print(f"\n⚡ Chunking starts audio ~{speedup:.1f}x sooner on average.")

    # Generate Plot
    plt.figure(figsize=(10, 7))
    box = df.boxplot(
        column=["Full Response (No Chunking)", "Punctuation Chunker"],
        patch_artist=True,
        return_type='dict'
    )

    # Box colors (Orange for Full, Light Blue for Punctuation)
    colors = ['#ffcc99', '#99ccff']
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)

    plt.title("TTFA Latency Comparison: Full Response vs Punctuation Chunker", fontsize=14, fontweight='bold')
    plt.ylabel("Wait seconds before audio (TTFA Latency)", fontsize=12)
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)

    # Save and show the image
    plt.tight_layout()
    plt.savefig("benchmark_ttfa_punctuation.png", dpi=300)
    print("\n✅ Plot saved as 'benchmark_ttfa_punctuation.png'")
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
