#!/usr/bin/env python3
"""MCP Server for Kokoro TTS using MLX."""

import asyncio
import logging
import os
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from mlx_audio.tts.audio_player import AudioPlayer
from mlx_audio.tts.utils import load_model


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default model and voice
MODEL_NAME = "mlx-community/Kokoro-82M-bf16"  
DEFAULT_VOICE = "af_heart"

# Global model and player instances (loaded once at startup)
tts_model = None
audio_player = None


async def init_model():
    """Initialize and load the Kokoro TTS model into memory."""
    global tts_model, audio_player
    logger.info(f"Loading Kokoro model: {MODEL_NAME}")
    tts_model = load_model(model_path=MODEL_NAME)
    audio_player = AudioPlayer(sample_rate=tts_model.sample_rate)
    logger.info("Model loaded successfully and ready in RAM")


async def speak_text(text: str, voice: Optional[str] = None) -> str:
    """Generate and play speech from text."""
    if tts_model is None:
        raise RuntimeError("TTS model not initialized")

    voice_name = voice or DEFAULT_VOICE
    # Extract language code from voice name (first character)
    lang_code = voice_name[0].lower() if voice_name else "a"

    logger.info(f"Generating speech for text: '{text[:50]}...' with voice: {voice_name} (lang={lang_code})")

    # Generate audio using pre-loaded model with correct language code
    results = tts_model.generate(
        text=text,
        voice=voice_name,
        speed=1.0,
        lang_code=lang_code,
        temperature=0.7,
        max_tokens=1200,
        verbose=False,
        stream=False,
        streaming_interval=2.0,
    )

    # Play generated audio and wait for completion
    for result in results:
        audio_player.queue_audio(result.audio)

    # Wait for audio to finish playing
    audio_player.wait_for_drain()

    return f"Successfully played speech with voice '{voice_name}'"


async def list_available_voices() -> str:
    """List locally available Kokoro voices."""
    logger.info("Listing locally available voices from HuggingFace cache")

    try:
        # Get local cache directory
        cache_dir = os.environ.get("HF_HUB_CACHE") or os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface", "hub"
        )

        # Convert model name to cache directory format
        model_dir_name = "models--" + MODEL_NAME.replace("/", "--")
        model_path = Path(cache_dir) / model_dir_name

        if not model_path.exists():
            return f"Model not found in local cache at {model_path}\nPlease run the model first to download it."

        # Find snapshots directory
        snapshots_dir = model_path / "snapshots"
        if not snapshots_dir.exists():
            return f"No snapshots found in cache"

        # Get most recent snapshot
        snapshot_dirs = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        if not snapshot_dirs:
            return "No snapshot directories found"

        # Find voices directory
        voices_dir = snapshot_dirs[0] / "voices"
        if not voices_dir.exists():
            return f"No voices directory found at {voices_dir}"

        # Get all .pt files
        voice_files = sorted(voices_dir.glob("*.pt"))
        voice_names = [f.stem for f in voice_files]

        if not voice_names:
            return "No voices found in local cache"

        # Format the output
        voice_list = "\n".join(f"- {name}" for name in voice_names)
        return f"Locally available Kokoro voices ({len(voice_names)} total):\n{voice_list}\n\nCache location: {voices_dir}"

    except Exception as e:
        logger.error(f"Error listing voices: {e}")
        return f"Error listing voices: {str(e)}"


async def main():
    """Run the MCP server."""
    # Initialize model at startup
    await init_model()

    # Create MCP server
    server = Server("mcp-tts-kokoro")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        """List available tools."""
        return [
            Tool(
                name="speak",
                description="Convert text to speech using Kokoro TTS and play it immediately. Uses MLX for fast inference with models loaded in RAM.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The text to convert to speech",
                        },
                        "voice": {
                            "type": "string",
                            "description": f"The Kokoro voice name to use (optional, defaults to '{DEFAULT_VOICE}')",
                        },
                    },
                    "required": ["text"],
                },
            ),
            Tool(
                name="list_voices",
                description="List all locally cached Kokoro voice models. Only shows voices that have been downloaded to the local HuggingFace cache.",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            )
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        """Handle tool calls."""
        if name == "speak":
            text = arguments.get("text")
            if not text:
                raise ValueError("Text argument is required")

            voice = arguments.get("voice")
            result = await speak_text(text, voice)
            return [TextContent(type="text", text=result)]

        elif name == "list_voices":
            result = await list_available_voices()
            return [TextContent(type="text", text=result)]

        else:
            raise ValueError(f"Unknown tool: {name}")

    # Run server
    async with stdio_server() as (read_stream, write_stream):
        logger.info("MCP TTS Kokoro server started")
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())
