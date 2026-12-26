"""Setting Memclaw up from the terminal.

Public:

- `run_setup`, `needs_setup`, `print_logo` (wizard.py): the setup wizard,
  run on first start and by `memclaw configure`. It asks for the settings
  declared with a question in memclaw.config and saves ~/.memclaw/.env.
- `run_doctor` (doctor.py): `memclaw doctor`, which tries the models that
  run search and voice (the wizard shows the same report after saving).
- `ensure_local_models` (doctor.py): downloads the local models if they are
  chosen and not there yet (Docker has no wizard to do it).

The prompts themselves (numbered choice, masked input) are in
memclaw.terminal_input, below the backends, which ask their own questions.
Other code imports from `memclaw.setup`, not from the modules inside.
"""

from .doctor import ensure_local_models, run_doctor
from .wizard import needs_setup, print_logo, run_setup

__all__ = ["ensure_local_models", "needs_setup", "print_logo", "run_doctor", "run_setup"]
