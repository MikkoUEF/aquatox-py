# Contributing to aquatox-py

Thank you for your interest. Bug reports, questions about results, documentation fixes and code changes
are all welcome.

## Licence of contributions

aquatox-py is distributed under the Common Public License 1.0 ([LICENSE](LICENSE)). By opening a pull
request you agree that your contribution is distributed under the same licence (CPL-1.0, section 3), and
you confirm that you have the right to contribute it. A file translated from the AQUATOX Delphi source
keeps the AQUATOX copyright line in its header.

## Running the tests

```
git clone https://github.com/MikkoUEF/aquatox-py
cd aquatox-py
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -n auto
```

Some tests compare with output of Windows AQUATOX 3.2 and need reference files that are not distributed.
They skip and name the file. `python scripts/list_reference_files.py` lists them, and
[docs/verification.md](docs/verification.md) explains how to supply your own (`AQUATOX_PY_REFERENCES`).
Slow tests run with `pytest --runslow`.

## Proposing a change

1. For anything larger than a small fix, open an issue first and describe the problem: the study (an EPA
   example study if possible), the command, what you expected and what you got.
2. Fork the repository, make the change on a branch, and add a test that fails without it.
3. Run the whole test suite. Do not weaken or delete a test to make a change pass; if a test is wrong,
   explain why in the pull request.
4. Open a pull request. Describe what changes for users, and whether results change in Aquatox mode,
   Corrected mode or both.

## Rules the code follows

- **Never invent a parameter value, a coefficient or a reference result.** If neither the study file nor
  the AQUATOX documentation supplies a value, fail with an error that names the missing field.
- **No interactive prompts.** Runs must work unattended.
- **Aquatox mode reproduces Windows AQUATOX 3.2.** A change that moves Aquatox-mode results needs evidence
  from the AQUATOX 3.2 source or documentation, cited in the code (file and routine, or equation number).
  Behaviour that differs from Windows belongs in Corrected mode and in [docs/modes.md](docs/modes.md).
- **Compare with tolerances, never with hashes.** Floating-point results differ between platforms in the
  last digits.
- **LF line endings.** On Windows, write text files with `newline=""`.

## References to development notes in comments

Many comments cite numbered development notes (`CLAUDE.md 5.48`) or work packets (`packet W1`) of the
private repository in which aquatox-py is developed. Those notes are not part of the package. The references
are kept as an audit trail of why the code is as it is. The comment or docstring that carries a reference
describes the behaviour itself, and every difference between the two model modes is described in
[docs/modes.md](docs/modes.md), so the code can be read without the notes.
