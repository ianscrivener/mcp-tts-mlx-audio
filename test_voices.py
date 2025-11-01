#!/usr/bin/env python3
"""Test all Kokoro voices with custom text."""

import os
import sys
from pathlib import Path

from huggingface_hub import try_to_load_from_cache, snapshot_download
from mlx_audio.tts.audio_player import AudioPlayer
from mlx_audio.tts.utils import load_model


MODEL_NAME = "mlx-community/Kokoro-82M-bf16"


def get_local_voices():
    """Get all locally downloaded voice names from HuggingFace cache."""
    # Try to find the model in the local cache
    cache_dir = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub"
    )

    # Convert model name to cache directory format
    model_dir_name = "models--" + MODEL_NAME.replace("/", "--")
    model_path = Path(cache_dir) / model_dir_name

    if not model_path.exists():
        print(f"Warning: Model not found in local cache at {model_path}")
        return []

    # Find the snapshots directory (should contain one or more snapshot hashes)
    snapshots_dir = model_path / "snapshots"
    if not snapshots_dir.exists():
        print(f"Warning: No snapshots found at {snapshots_dir}")
        return []

    # Get the most recent snapshot (usually there's only one)
    snapshot_dirs = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    if not snapshot_dirs:
        print("Warning: No snapshot directories found")
        return []

    # Look for voices directory in the snapshot
    voices_dir = snapshot_dirs[0] / "voices"
    if not voices_dir.exists():
        print(f"Warning: No voices directory found at {voices_dir}")
        return []

    # Get all .pt files
    voice_files = sorted(voices_dir.glob("*.pt"))
    voice_names = [f.stem for f in voice_files]

    print(f"Found {len(voice_names)} voices in local cache: {voices_dir}\n")
    return voice_names


def get_language_code(voice_name: str) -> str:
    """Extract language code from voice name (e.g., 'af_heart' -> 'a', 'bf_alice' -> 'b')."""
    # The first character of the voice name is the language code
    if voice_name:
        return voice_name[0].lower()
    return "a"  # Default to American English


def format_voice_name(voice_name: str) -> str:
    """Format voice name for speech (e.g., 'af_heart' -> 'A F heart')."""
    # Replace underscores with spaces and add spaces between letters
    parts = voice_name.split("_")
    if len(parts) >= 2:
        prefix = " ".join(parts[0].upper())  # 'af' -> 'A F'
        suffix = parts[1]
        return f"{prefix} {suffix}"
    return voice_name


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_voices.py \"Your text here\"")
        print("Example: python test_voices.py \"Mary had a little lamb\"")
        sys.exit(1)

    user_text = sys.argv[1]

    # Get locally available voices first
    voices = get_local_voices()
    if not voices:
        print("Error: No voices found in local cache. Please download the model first.")
        sys.exit(1)

    print(f"Loading Kokoro model: {MODEL_NAME}")
    model = load_model(model_path=MODEL_NAME)
    audio_player = AudioPlayer(sample_rate=model.sample_rate)
    print("Model loaded successfully\n")

    print(f"Testing {len(voices)} voices with text: \"{user_text}\"\n")

    for i, voice_name in enumerate(voices, 1):
        voice_display = format_voice_name(voice_name)
        full_text = f"Voice model {voice_display}. {user_text}"
        lang_code = get_language_code(voice_name)

        print(f"[{i}/{len(voices)}] {voice_name} (lang={lang_code}): {full_text}")

        # Generate audio with correct language code
        results = model.generate(
            text=full_text,
            voice=voice_name,
            speed=1.0,
            lang_code=lang_code,
            temperature=0.7,
            max_tokens=1200,
            verbose=False,
            stream=False,
        )

        # Play audio and wait for it to finish
        for result in results:
            audio_player.queue_audio(result.audio)

        # Wait for audio to finish playing before moving to next voice
        audio_player.wait_for_drain()

    print("\n✅ All voices tested successfully!")


if __name__ == "__main__":
    main()
