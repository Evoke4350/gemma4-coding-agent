# Contributing

Thanks for your interest in improving this project! It's small and dependency-free,
so getting started is easy.

## Ground rules

- **Standard library only.** No third-party runtime dependencies — no `requests`,
  `httpx`, or the `anthropic` SDK. HTTP is `urllib`, JSON is `json`, subprocess is
  `subprocess`. Keep it that way.
- **Tests come first.** This project is built test-first. New behavior needs a
  failing test before the implementation, and bug fixes need a test that
  reproduces the bug. See the existing tests for the style.
- **Keep the seams testable.** Inject dependencies (the HTTP opener, the client,
  I/O functions) rather than reaching for globals, so units can be tested in
  isolation without a live server.

## Development setup

No install step is required to run or test the code:

```bash
git clone https://github.com/Evoke4350/gemma4-coding-agent.git
cd gemma4-coding-agent
python3 -m unittest discover -s tests -v
```

Optionally install it as an editable package to get the `coding-agent` command:

```bash
python3 -m pip install -e .
```

## Running the agent locally

Point it at any Anthropic-compatible Messages API endpoint:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:1234 ANTHROPIC_MODEL=local-model \
  python3 -m coding_agent "list the files here"
```

## Submitting changes

1. Fork the repo and create a branch.
2. Add or update tests, then make them pass.
3. Run the full suite: `python3 -m unittest discover -s tests`.
4. Open a pull request describing what changed and why. CI runs the suite on
   Python 3.8–3.13; please make sure it's green.

## Reporting bugs

Open an issue with a minimal reproduction: the command you ran, the relevant
environment variables (redact any keys), and what you expected versus what
happened.
