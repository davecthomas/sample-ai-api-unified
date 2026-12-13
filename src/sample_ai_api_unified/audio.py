"""Play generated audio through a command-line player."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_LOGGER = logging.getLogger(__name__)


def _sniff_extension(audio: bytes) -> str:
    if audio[:4] == b"RIFF":
        return ".wav"
    if audio[:3] == b"ID3" or audio[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return ".mp3"
    if audio[:4] == b"OggS":
        return ".ogg"
    if audio[:4] == b"fLaC":
        return ".flac"
    return ".wav"


def _player_command(path: Path) -> list[str] | None:
    if sys.platform == "darwin" and shutil.which("afplay"):
        return ["afplay", str(path)]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)]
    if shutil.which("aplay") and path.suffix == ".wav":
        return ["aplay", "-q", str(path)]
    return None


def play_audio(audio: bytes) -> Path | None:
    """Play audio through a command-line player, then delete the temporary file.

    Returns None when it played, or the saved file's path when no player is
    installed, so the caller can say where the audio is.
    """
    if not audio:
        return None
    with tempfile.NamedTemporaryFile(suffix=_sniff_extension(audio), delete=False) as handle:
        handle.write(audio)
        temp_path = Path(handle.name)
    command = _player_command(temp_path)
    if command is None:
        _LOGGER.warning("No audio player found; audio saved to %s", temp_path)
        return temp_path
    try:
        subprocess.run(command, check=False)
    finally:
        temp_path.unlink(missing_ok=True)
    return None
