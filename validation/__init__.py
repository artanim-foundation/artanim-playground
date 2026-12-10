"""Validation pipeline utilities."""

import os
import platform
from pathlib import Path


def find_unity_editor() -> str | None:
    """Auto-detect Unity editor binary across platforms.

    Search order:
      - UNITY_EDITOR_PATH env var (override for CI or non-standard installs)
      - Platform-specific Unity Hub paths (iterates installed versions, picks latest)
      - Linux: also checks /opt/unity/Editor/Unity (single-version apt install)
    """
    env_path = os.environ.get('UNITY_EDITOR_PATH')
    if env_path and Path(env_path).exists():
        return env_path

    system = platform.system()

    if system == 'Windows':
        hub_dir = Path('C:/Program Files/Unity/Hub/Editor')
        if hub_dir.exists():
            for version_dir in sorted(hub_dir.iterdir(), reverse=True):
                binary = version_dir / 'Editor' / 'Unity.exe'
                if binary.exists():
                    return str(binary)

    elif system == 'Darwin':
        hub_dir = Path('/Applications/Unity/Hub/Editor')
        if hub_dir.exists():
            for version_dir in sorted(hub_dir.iterdir(), reverse=True):
                binary = version_dir / 'Unity.app' / 'Contents' / 'MacOS' / 'Unity'
                if binary.exists():
                    return str(binary)

    elif system == 'Linux':
        # Unity Hub install: ~/Unity/Hub/Editor/{version}/Editor/Unity
        hub_dir = Path.home() / 'Unity' / 'Hub' / 'Editor'
        if hub_dir.exists():
            for version_dir in sorted(hub_dir.iterdir(), reverse=True):
                binary = version_dir / 'Editor' / 'Unity'
                if binary.exists():
                    return str(binary)
        # Single-version apt/manual install
        apt_path = Path('/opt/unity/Editor/Unity')
        if apt_path.exists():
            return str(apt_path)

    return None


def windows_unity_env(env: dict) -> dict:
    """Add Windows-only env vars needed by Unity batch mode (UPM package manager).

    Only sets PROGRAMDATA/ALLUSERSPROFILE on Windows. Returns the env dict for chaining.
    """
    if platform.system() == 'Windows':
        env.setdefault('PROGRAMDATA', r'C:\ProgramData')
        env.setdefault('ALLUSERSPROFILE', r'C:\ProgramData')
    return env
