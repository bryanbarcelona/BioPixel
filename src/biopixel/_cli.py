"""Private CLI implementation for BioPixel.

Entry point registered in pyproject.toml:
    [project.scripts]
    biopixel = "biopixel._cli:main"

This module is an implementation detail — not part of the public library API.
Use `uvx biopixel`, `pipx run biopixel`, or `biopixel` (post-install) to invoke.
Use `python -m biopixel` to launch via __main__.py.
"""

from __future__ import annotations

import argparse
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Optional

from biopixel.pipeline.pla import pla_analysis_run
from biopixel.pipeline.profiling import podosome_profile_run

_VERSION = version('biopixel')

BANNER = rf"""
________      ___      ________      ________    ___      ___    ___  _______       ___
|\   __  \    |\  \    |\   __  \    |\   __  \  |\  \    |\  \  /  /||\  ___ \     |\  \
\ \  \|\ /_   \ \  \   \ \  \|\  \   \ \  \|\  \ \ \  \   \ \  \/  / /\ \   __/|    \ \  \
 \ \   __  \   \ \  \   \ \  \\\  \   \ \   ____\ \ \  \   \ \    / /  \ \  \_|/__   \ \  \
  \ \  \|\  \   \ \  \   \ \  \\\  \   \ \  \___|  \ \  \   /     \/    \ \  \_|\ \   \ \  \____
   \ \_______\   \ \__\   \ \_______\   \ \__\      \ \__\ /  /\   \     \ \_______\   \ \_______\
    \|_______|    \|__|    \|_______|    \|__|       \|__|/__/ /\ __\     \|_______|    \|_______|
                                                          |__|/ \|__|

===================================================================
        BioPixel Microscopy Analysis Suite  v{_VERSION}
===================================================================
Quick Start:
  biopixel pla <path>        — PLA signal spatial mapping
  biopixel podosome <path>   — 3D radial intensity profiling
  biopixel models            — show model paths and status
  biopixel --help            — full usage
"""


def _prompt(prompt: str, *, required: bool = True) -> str:
    """Read a line of user input, re-prompting if required and empty.

    Args:
        prompt: Text displayed to the user.
        required: If True, empty input is rejected.

    Returns:
        Non-empty string (or empty string when required=False).
    """
    while True:
        value = input(prompt).strip()
        if value or not required:
            return value
        print('Error: This field is required.')


def _interactive_mode() -> None:
    """Run the interactive CLI menu for users who prefer guided input."""
    print(BANNER)
    print('Interactive Mode\n')

    analysis = _prompt(
        'Select analysis:\n'
        '1) PLA Signal Mapping\n'
        '2) Podosome Radial Profiling\n'
        '> '
    )

    if analysis not in ('1', '2'):
        print('Invalid selection.')
        raise SystemExit(1)

    input_path = _prompt('Input directory path: ')
    output_path = _prompt('Output directory [optional, press Enter to skip]: ', required=False) or None

    if analysis == '1':
        pla_analysis_run(input_path, output_path)
    else:
        podosome_profile_run(input_path, output_path)


def _cli_mode() -> None:
    """Run the argument-based CLI mode.

    Falls back to interactive mode if no valid subcommand is recognised,
    preserving the original tool behaviour for users who omit the command.
    """
    # exit_on_error=False (Python 3.9+) lets us catch parse failures ourselves.
    parser = argparse.ArgumentParser(
        prog='biopixel',
        description='BioPixel microscopy analysis suite',
        add_help=True,
        exit_on_error=False,
    )
    parser.add_argument('--version', action='version', version=f'biopixel {_VERSION}')

    subparsers = parser.add_subparsers(dest='command', metavar='<command>')

    # PLA command
    pla_parser = subparsers.add_parser('pla', help='PLA signal spatial mapping')
    pla_parser.add_argument('path', help='Experiment directory or image file')
    pla_parser.add_argument('-o', '--output', metavar='DIR', help='Output directory for plots')

    # Podosome command
    podo_parser = subparsers.add_parser('podosome', help='3D radial intensity profiling')
    podo_parser.add_argument('path', help='Experiment directory or image file')
    podo_parser.add_argument('-o', '--output', metavar='DIR', help='Output directory for plots')

    # Models info command
    subparsers.add_parser('models', help='Show model paths and installation status')

    try:
        args = parser.parse_args()
    except (argparse.ArgumentError, argparse.ArgumentTypeError):
        _interactive_mode()
        return

    print(BANNER)

    if args.command == 'pla':
        pla_analysis_run(args.path, getattr(args, 'output', None))

    elif args.command == 'podosome':
        podosome_profile_run(args.path, getattr(args, 'output', None))

    elif args.command == 'models':
        from biopixel.config import ModelRegistry
        registry = ModelRegistry()
        print(f'Model search path: {registry.base_path}\n')
        print('Expected model locations:')
        for name, path in (('macrophage', registry.macrophage), ('podosomes', registry.podosomes)):
            status = 'OK' if path.exists() else 'MISSING'
            print(f'  [{status}] {name}: {path}')
        print(f'\nTo install models, place them in:\n  {registry.user_path}')

    else:
        _interactive_mode()


def main() -> None:
    """Entry point for `biopixel` console script and `python -m biopixel`."""
    if len(sys.argv) > 1:
        _cli_mode()
    else:
        _interactive_mode()
