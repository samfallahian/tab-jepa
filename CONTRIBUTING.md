# Contributing to TabJEPA

Bug reports, documentation fixes, and code improvements are welcome.

## Report a bug or suggest a change

Search the [TabJEPA issues](https://github.com/samfallahian/tab-jepa/issues) before opening one. Include the command, config, seed, device, Python and PyTorch versions, and the expected and actual behavior. Use a small fictional dataset for a reproducer and keep private source rows, checkpoints, and generated data out of issues and pull requests. For larger changes, open an issue to discuss the idea first.

## Open a pull request

1. Fork the repository on GitHub, clone your fork, and create a branch for your change.
2. From the repository root, use Python 3.10–3.13 and [uv](https://docs.astral.sh/uv/) to install the development dependencies and run the tests.

   ```sh
   uv sync --extra dev
   .venv/bin/python -m pytest
   ```

3. Use [Conventional Commits](#commit-messages) for your commit messages.
4. Push your branch to your fork and open a pull request. Describe what changed, how you checked it, and link to any related issue.

For changes to training, generation, or evaluation, put `adults.csv` in `data/` and run the Adult smoke pipeline from the repository root.

```sh
scripts/run_benchmarks.sh --datasets adult --smoke --device cpu
```

See the [main README](README.md) for dataset and run instructions, and the [paper README](paper/README.md#rebuild) for rebuilding the submission files.

## Commit messages

Start each commit message with a type, an optional scope in parentheses, and a colon and space before a short description.

- `feat(sampling): add a matching diagnostic` for a new feature.
- `fix(imputation): preserve explicitly observed nulls` for a bug fix.
- `docs: update the Adult benchmark example` for a documentation change.
- `test: cover derived fields during completion` for a test change.

Mark breaking changes with `!` before the colon, as in `feat(cli)!: rename the output flag`, or explain the change in a `BREAKING CHANGE:` footer.

See the [Conventional Commits specification](https://www.conventionalcommits.org/en/v1.0.0/) for the full rules.
