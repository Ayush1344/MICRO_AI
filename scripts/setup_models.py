"""One-time model downloader for Micro.

Downloads:
  - Piper voice "en_US-lessac-medium" (onnx + config, ~63 MB) -> models/piper/
  - Qwen 2.5 1.5B int4 OpenVINO (~890 MB) -> Qwen2.5-1.5B-Instruct-int4-ov/

Everything is skipped if already present. Run once after `pip install -r requirements.txt`:
    python scripts/setup_models.py
"""
import os
import sys

from huggingface_hub import hf_hub_download, snapshot_download

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO_ROOT)

PIPER_REPO = "rhasspy/piper-voices"
PIPER_SUBFOLDER = "en/en_US/lessac/medium"
PIPER_FILES = ["en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"]
PIPER_DIR = os.path.join("models", "piper")

QWEN_REPO = "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov"
QWEN_DIR = "Qwen2.5-1.5B-Instruct-int4-ov"

MOONSHINE_REPO = "UsefulSensors/moonshine-tiny"
MOONSHINE_DIR = os.path.join("models", "moonshine-tiny")


def piper_ready() -> bool:
    return all(os.path.exists(os.path.join(PIPER_DIR, f)) for f in PIPER_FILES)


def qwen_ready() -> bool:
    return os.path.exists(os.path.join(QWEN_DIR, "openvino_model.xml"))


def moonshine_ready() -> bool:
    return os.path.exists(os.path.join(MOONSHINE_DIR, "model.safetensors"))


def download_moonshine() -> bool:
    """Download Moonshine Tiny STT (~105 MB) for fully offline use."""
    if moonshine_ready():
        print(f"[skip] Moonshine STT already in {MOONSHINE_DIR}/")
        return True
    print(f"[3/3] Downloading Moonshine Tiny (~105 MB) -> {MOONSHINE_DIR}/ ...")
    try:
        snapshot_download(MOONSHINE_REPO, local_dir=MOONSHINE_DIR)
        print(f"  ok  {MOONSHINE_DIR}/")
        return True
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"  ERROR downloading Moonshine: {e}")
        return False


def download_wakeword() -> bool:
    """Ensure openWakeWord feature models exist locally."""
    wake_dir = os.path.join("models", "wakeword")
    needed = ["melspectrogram.onnx", "embedding_model.onnx"]
    if all(os.path.exists(os.path.join(wake_dir, f)) for f in needed):
        print(f"[skip] Wake word models already in {wake_dir}/")
        return True
    try:
        from openwakeword.utils import download_models

        download_models(["hey_jarvis"], target_directory=wake_dir)
        print(f"  ok  {wake_dir}/")
        return True
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"  ERROR downloading wake word models: {e}")
        return False


def main() -> int:
    failed = False

    # --- Piper voice ---
    if piper_ready():
        print(f"[skip] Piper voice already in {PIPER_DIR}/")
    else:
        print(f"[1/2] Downloading Piper voice '{PIPER_SUBFOLDER.split('/')[-1]}' ...")
        os.makedirs(PIPER_DIR, exist_ok=True)
        for f in PIPER_FILES:
            dest = hf_hub_download(
                PIPER_REPO, f,
                subfolder=PIPER_SUBFOLDER,
                local_dir="models",
            )
            # hf_hub_download preserves the subfolder structure under local_dir;
            # flatten into models/piper/
            target = os.path.join(PIPER_DIR, f)
            if os.path.abspath(dest) != os.path.abspath(target):
                if os.path.exists(target):
                    os.remove(target)
                os.replace(dest, target)
            print(f"  ok  {target}")

    # --- Qwen ---
    if qwen_ready():
        print(f"[skip] Qwen model already in {QWEN_DIR}/")
    else:
        print("[2/2] Downloading Qwen 2.5 1.5B int4 (OpenVINO) — ~890 MB, this may take a while ...")
        try:
            snapshot_download(QWEN_REPO, local_dir=QWEN_DIR)
            print(f"  ok  {QWEN_DIR}/")
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"  ERROR downloading Qwen: {e}")
            print("  LiveDemo.py will retry this download automatically on first launch.")
            failed = True

    # --- Moonshine STT ---
    if not download_moonshine():
        failed = True

    # --- Wake word ---
    if not download_wakeword():
        failed = True

    print("\nDone." if not failed else "\nDone with warnings.")
    if piper_ready() and qwen_ready() and moonshine_ready():
        print("You can now run:  Start_Micro.bat   (or: python LiveDemo.py)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
