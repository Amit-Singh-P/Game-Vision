# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate    # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Running tests

```bash
python -m pytest
python -m pytest --cov=gamevision --cov-report=term-missing
```

Tests must not require a GPU, a trained model, or real video footage --
use `MockDetector` and synthetic `Track`/`Detection` objects (see existing
tests under `tests/` for the pattern).

## Adding a new game configuration

1. Copy `configs/game_config.yaml` to e.g. `configs/my_game.yaml`.
2. Rename the `classes:` keys to your game's objects.
3. Adjust `detection`, `tracking`, and `game_state` thresholds as needed.
4. Run `python -m gamevision validate --config configs/my_game.yaml`.

No pipeline code should need to change -- if it does, that's a bug in the
game-agnosticism of the pipeline, please file an issue.

## Adding a new Detector or Tracker backend

Implement the `Detector` (`detection/base.py`) or `Tracker`
(`tracking/base.py`) abstract interface. Do not special-case a new backend
anywhere else in the pipeline -- `pipeline/processor.py` should only ever
depend on the abstract interfaces.

## Code style

- PEP 8, type hints on public functions/methods, docstrings on public
  classes.
- Prefer small, single-responsibility functions over large ones.
- Use `pathlib.Path`, not raw path strings.
- No hardcoded absolute paths, no bare `except:`, no silent failure --
  raise a clear, specific exception or log at an appropriate level.

## Reporting issues

Please include: your `game_config.yaml`, the exact CLI command you ran,
the full error/traceback, and (if related to detection/tracking quality) a
short clip or a few representative frames.
