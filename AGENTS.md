# AGENTS.md

Guidance for coding agents working in this repository.

## What this is

BlackRo runs BlackJAX algorithms on NumPyro models: `blackro.<name>(model, ...)` stands for `blackjax.<name>(logdensity_fn, ...)`. NumPyro's maintainers do not want to carry a BlackJAX integration (pyro-ppl/numpyro#2124), so this package is the connecting layer. The modules have the names of BlackJAX's subpackages, and one module holds a whole family: `mcmc.py`, `sgmcmc.py`, `adaptation.py`, `vi.py`, `smc.py`, `ns.py`, with the shared helpers in `util.py`, the names in `names.py` and the type aliases in `typing.py`.

The design context lives in this file, in the docstrings of the classes and in the example notebooks under `docs/examples/`; read the relevant ones before a non-trivial change. Two rules hold for every entry:

- **Rule A: the model takes the place of the log density.** Every argument of BlackJAX keeps BlackJAX's name and goes to the place where BlackJAX takes it (constructor, `init`, `step`, the tuner). Everything after the model is keyword-only. Arguments that BlackRo adds (`num_draws`, `num_particles`, `max_iterations`, `latent`) are listed in the docstring of the entry.
- **Rule B: an entry adapts inputs and outputs and never replaces BlackJAX's arithmetic.** BlackRo never writes a number of its own into a BlackJAX state and never puts one in the place of a number that BlackJAX computed, except to mark a failure (a `NaN` step size or log density after a collapsed tuner, marked draws of a run that did not converge). An algorithm that would need a repair to be correct gets no entry: `orbital_hmc`, `schrodinger_follmer` and `partial_posteriors_smc` have none, and `tests/test_package.py` lists the reason for each.

There are two kinds of entry:

- **MCMC and stochastic gradient samplers return a `BlackJAXKernel`** for `numpyro.infer.MCMC`. `adaptation` is `"default"`, `None` or a function `logdensity_fn -> AdaptationAlgorithm`. With the default tuner a keyword goes to every place that names it; the two exceptions per tuner (what it passes on, what it sets) are declared in the `_Tuner` table of `blackro/mcmc.py`.
- **Variational, SMC and nested sampling entries return an object with `run(rng_key, *model_args, **model_kwargs)`,** which returns a `NamedTuple` of arrays. `run` compiles nothing itself and works under `jax.jit` and `jax.vmap`.

The decisions behind the kernel:

- **One kernel class.** Every BlackJAX MCMC sampler is called as `algorithm(logdensity_fn, **parameters)` and returns an `init`/`step` pair. `BlackJAXKernel` relies only on that shape, so a sampler that is not in `blackjax` runs through it unchanged.
- **NumPyro's `MCMC` runs the loop of an MCMC entry.** Chain methods, thinning, `extra_fields`, `Predictive`, pickling and the ArviZ converter come from NumPyro.
- **The adaptation runs inside `init`,** and the loop then skips `num_warmup` iterations (the `skip` counter of `KernelState`). BlackJAX's adaptations expose only a `run` function, so they cannot be stepped inside NumPyro's loop. The cost is that a run compiles two programs.
- **Tuned arrays live in the state, static settings on the kernel.** `MCMC` compiles the sampling loop once for all chains, so a value that differs per chain must travel in the state. `init` is compiled, which makes "is it an array" a fact: a value that depends on the data cannot leave a compiled function as a Python number.
- **One density per kernel.** The first `init` builds the log density, and every chain and later run uses it. A second density would not match the compiled loop, and the chain would freeze.
- **The minibatch is a PRNG key.** BlackJAX passes an opaque minibatch to the gradient estimator. The kernel seeds the model with it, and the model's own subsampled plate or `numpyro.prng_key()` picks the rows.
- **SMC and nested sampling run in one compiled loop with fixed-size buffers.** A compiled function cannot raise, so a run that did not reach the posterior returns `converged=False` and marked draws (`util.mark_unconverged`), never draws that look like a result.
- **The guide of a variational entry is recorded by `run`:** the names of the leaves and the tree definition of BlackJAX's state and the names of the `param` sites of the model, no shapes and no log density. So the guide belongs to the last trace of `run`.
- **A wrong call fails when the entry is built,** with the name of the entry in the message: `util.keywords` reads BlackJAX's signature and `util.check_keywords` raises for a keyword that BlackJAX does not have or a required one that is missing.
- **What could go wrong without an error raises instead.** This is the main thing the package adds over hand-written glue. A change that makes a wrong result possible without an error needs a guard and a test. `elliptical_slice` raises in single precision for this reason: BlackJAX's slice loop can run without end there.

Dependencies: the package depends on `blackjax` and `numpyro` only (`jax` comes with both). `arviz` is a dev dependency: the ArviZ conversion is part of the contract and is tested, and the package imports ArviZ in one place only, inside `util.inference_adapter` when that function is called, so `import blackro` never needs it. The extras are `dev`, `docs` and the umbrella `all`; there are no dependency groups, so `uv sync --extra all` builds the environment.

**BlackJAX and NumPyro change often, and this package follows them.** When an old release of one of them does not work with the code, raise the lower bound in `pyproject.toml`; write no compatibility branch for it. The `minimum-versions` job of CI reads the lower bounds from `pyproject.toml`, and the weekly `upstream` workflow runs the suite against the `main` branches of both libraries. The kernel depends on things that can change without notice: NumPyro marks `initialize_model`, `potential_energy`, `constrain_fn` and `compute_log_probs` as experimental, `MCMC` reads the private attribute `_sample_fn` of a kernel, ArviZ reads `_max_tree_depth`, and the BlackJAX attribute names that the kernel reads are listed in `blackro/names.py`.

## Conventions

- **Functional style:** besides the kernel classes, everything is a pure function. Pass PRNG keys explicitly and split them with `jax.random.split`. Functions take one unconstrained position; `jax.vmap` makes batches.
- **`rng_key` first:** every function that consumes randomness takes `rng_key` as its first parameter (first after `self` for methods), required and positional.
- **BlackJAX names inside, NumPyro names outside:** sampler and adaptation parameters keep BlackJAX's names (`target_acceptance_rate`, `max_num_doublings`). `KernelState` answers to NumPyro's names (`z`, `diverging`, `potential_energy`, `energy`, `num_steps`, `accept_prob`, `adapt_state`), because `MCMC` and ArviZ's NumPyro converter read those.
- **A parameter is given once.** `BlackJAXKernel._build` passes the user's parameters, the static ones and the tuned ones as separate keyword arguments, so a duplicate is Python's own `TypeError`. Keep it that way: a merged dictionary would let one value win without a message.
- **The one side effect in traced code:** `init` assigns `self._static` while `jax.jit` traces the adaptation, and stores the compiled function in `self._warmup`. `_static` is reset only when a new function is compiled. Keep the two together.
- **Integer literals:** write integers with four or more digits with underscore separators: `1_000`, `10_000`.
- **Package name:** prose, titles and figure labels say BlackRo, without code formatting. Lowercase `blackro` is only for code: the import, the PyPI name, paths and URLs.
- **Names:** a fixed value that the package compares against, reads by name or passes on lives in `blackro/names.py` as a `Final` attribute of a plain class (`Field`, `Info`, `State`, `SiteType`, `Parameter`, `Tempering`) or as a module-level `Final` constant with an attribute docstring. Package code (`blackro/`, `scripts/`) never spells these values as literals, also not inside `==`, `in`, `hasattr` or `getattr`; one test in `tests/test_package.py` checks it. Tests, notebooks, docstrings and the README keep the literals on purpose: they pin the values, which users type in `extra_fields`. `names.py` imports nothing from the package and is documented in the reference (section *Names*).

  Where a value goes depends on its kind:

  | Kind of value | Home | Example |
  |---|---|---|
  | NumPyro name of a `KernelState` field | `names.Field` | `Field.DIVERGING` |
  | BlackJAX attribute that the package reads by name | `names.Info`, `names.State` | `Info.NONANS`, `State.POSITION` |
  | NumPyro site type that the package matches | `names.SiteType` | `SiteType.SAMPLE` |
  | BlackJAX parameter that an entry routes, sets or reads by name | `names.Parameter`, `names.Tempering` | `Parameter.STEP_SIZE` |
  | Number or seed that the code depends on | a module-level `Final` in `names.py` | `POSTPROCESS_SEED` |
  | Key of NumPyro's message protocol | a literal | `site["type"]` |
  | Default of a public parameter | a literal in the signature, or a constant of `names.py` when functions share it | `target_acceptance_rate=0.8` |
  | Parameter name or value inside an error message | a literal | `'cross_chain=True needs ...'` |
  | Number that follows from the line it is on | a literal | the three keys of `random.split(key, 3)` |

- **No private imports across modules:** code under `blackro/` and `scripts/` never imports an underscore-prefixed `blackro` name from another module. When a helper is needed in a second module, give it a public name and list it in `reference:`. Tests may import a private helper.
- **Type aliases:** a hint that repeats across functions gets an alias with an attribute docstring in `blackro/typing.py` (`Model`, `Position`, `Adaptation`, ...), listed in `reference:`. Use `PyTree` and not `Any` for a state or an info of BlackJAX.
- **Comments** are one or two short lines, and only where the code cannot show the reason. The Apache license header at the top of each Python file is the exception: the `head_of_apache` pre-commit hook writes it.

## Hard requirements

- Every function (public and private) in `blackro/` and `scripts/` has complete input and return type hints, checked with `ty` and with ruff (`ANN`).
- Every public function, method, property and class has a complete NumPy-style docstring: `Parameters`, `Returns` and, when it raises, `Raises` (ruff `D` and `D417`). A module docstring is a summary line and at most a few lines on what the module returns.
- **Line length:** the formatter targets 99 characters, and `E501` only fires above 120. The 100 to 120 band is for lines the formatter cannot wrap (a trailing `# ty: ignore`, a long string literal); do not write new code past 99 on purpose.
- The package uses plain type hints. It has no runtime type checking and no shape annotations (`beartype` and `jaxtyping` are not dependencies).
- **Sampled values and `ty`:** NumPyro annotates `numpyro.sample` as returning `ArrayLike`, and BlackJAX types `AdaptationAlgorithm.run` without `num_steps`. `pyproject.toml` ignores the rules those two facts trigger under `tests/**` and `docs/examples/**`, and nothing else; write models and BlackJAX calls there as a user writes them. In `blackro/`, a `# ty: ignore[rule]` with the reason on the line above is the way to pass a BlackJAX type that is too narrow.

## Tests

For the tests, we use `pytest`. `make tests` runs the suite in parallel with pytest-xdist (`-n auto`); a plain `uv run pytest tests/test_foo.py` stays sequential for debugging.

- **Both precisions.** CI runs the suite in single and in double precision (`JAX_ENABLE_X64=1 uv run pytest -n auto`). The fixtures in `tests/conftest.py` draw their data as `float32`, so the data and the reference numbers are the same in both modes; keep the dtype argument when you add a fixture.
- **Statistical tests compare with a reference.** `REFERENCE` in `tests/conftest.py` holds the posterior means and standard deviations of the regression model from a long NumPyro NUTS run. `assert_matches` checks a sampler against it. A new MCMC entry gets a row in `SAMPLERS` of `tests/test_mcmc.py`. A new BlackJAX algorithm fails `tests/test_package.py` until it has an entry or a reason in `WITHOUT_AN_ENTRY`.
- **Every fixed bug gets the test that would have caught it,** named after the behavior, not the bug.
- **Keep the suite small.** A test must be able to fail for a bug that a user would meet. Write no test that repeats a constant or a signature, checks a type with `isinstance`, checks what Python, NumPyro or BlackJAX does on its own (keyword-only arguments, thinning), or tests another test. Test code that entries share through one entry, not through all of them. A rule about the source belongs in ruff.
- **Check that an option arrives.** Dropping an argument that a wrapper passes on by hand gives a valid run with other settings, and the statistical tests do not see it. Replace the BlackJAX function with a spy, as in `tests/test_adaptation.py`, or compare one value that the option changes.
- **The ArviZ contract** is `tests/test_arviz.py`. It follows the ArviZ guide "Converting NumPyro objects to DataTree"; when the guide changes, change the test with it.
- Do not add tests for notebook-specific claims: a test that compares the prose of one example notebook with its stored outputs breaks on every re-execution and checks no package behavior. `make notebooks` runs every notebook from top to bottom.
- A test says what it checks through its name. Add a short comment only for a constant or a trick that the name does not explain.
- `README.md` is a pytest doctest file (`--doctest-glob`): every `>>>` example in it runs in the suite, so keep the examples self-contained and prompt-formatted, and keep the blank line before each closing fence (without it pytest reads the fence as expected output). The README renders on three surfaces: GitHub, PyPI (`readme = "README.md"`) and the docs landing page (great-docs inlines it into `index.qmd`). Keep it short: a description, a few quickstart examples and the table of entries. Limits and gotchas go in the docstrings.

## Docstrings

We use NumPy-like docstrings: https://numpydoc.readthedocs.io/en/latest/format.html

### Docstring markup

The docs site renders docstrings as Quarto Markdown with great-docs (pinned to `great-docs==0.18.0`), which does not run any Sphinx or RST conversion for NumPy-style docstrings: `:func:`, `:class:`, `:math:` and `.. math::` show up literally. Write the markup great-docs renders:

- Code is a single-backtick span. Cross references are code spans that great-docs links against the API reference: `` `~~blackro.mcmc.BlackJAXKernel` `` links to the page and displays `BlackJAXKernel` (the `~~` prefix shortens the display; a single `~` breaks the link). A symbol only links when it is listed under `reference:` in `great-docs.yml`. great-docs also links a bare code span that matches a documented name by suffix, so a span such as `` `num_steps` `` links to `KernelState.num_steps`: reword when that is the wrong target.
- Math is `$...$` inline and a `$$` block on its own lines (blank line before and after); a docstring that contains a backslash is a raw string (`r"""`).
- Code blocks are fenced (```` ```python ````) after a sentence that ends in a colon, at the docstring's indentation; ruff's `docstring-code-format` reformats what parses as Python.
- Links are Markdown `[text](url)`.

## Documentation

The docs site is built with [great-docs](https://github.com/posit-dev/great-docs) (config in `great-docs.yml`) and published to https://juanitorduz.github.io/blackro/. Build it locally with `make docs` (or `make docs-preview`). Building the docs requires [Quarto](https://quarto.org/docs/get-started/), a system binary that is separate from the Python dependencies.

The API reference is a curated list under the `reference:` section of `great-docs.yml`. **When you add, rename or remove a public function or class, update `reference:` accordingly.** `tests/test_package.py` fails if a name of `blackro.__all__` is missing from the reference or if a listed name no longer exists.

great-docs also generates the agent-facing files at build time (`skill.md`, `llms.txt`, `llms-full.txt`) from `pyproject.toml`, the `reference:` sections and the docstrings. The hand-maintained part is the `skill:` block of `great-docs.yml` (decision table, gotchas, best practices): **update it when a convention of this file or a limit in a docstring changes.**

The site has two versions, and `scripts/build_docs.py` derives them at build time: the newest release tag (`MAJOR.MINOR.PATCH`) is the site root, and the current checkout is `/v/dev/`, with a version selector in the navbar. The script builds from a copy of `great-docs.yml` with a `versions:` block (the gitignored `great-docs.versions.yml`), so the block is never in the tracked file. A PR preview passes `--unversioned` and shows the checkout of the PR alone. **A release needs no docs step:** the `release` event rebuilds the site, and the new tag becomes the root.

Both versions render from the current checkout, and only the API reference follows the release: the script writes a snapshot of the package at the tag into the gitignored `.great-docs-cache/` (`great-docs api-snapshot`, which reads the source and does not import it), and the reference of the release keeps only the pages of the symbols in the snapshot. The limits that follow from this:

- The snapshot holds one symbol per reference page, so `great-docs.yml` sets `members_on_same_page: true`: a member with a page of its own loses the page on the release site.
- The prose, the example notebooks and the agent-facing files of the release site come from the current checkout. A link from a notebook or the README to a reference entry that is not released yet is dead on the release site until the next release, and `llms.txt` and `skill.md` list such an entry.
- A reference entry that is renamed or removed has no page on the release site until the next release. `numpyro_forecast` keeps such a URL alive with `MOVED_REFERENCE_PAGES` in its script; port that when the first entry moves.
- A reference entry that is imported from another package is not in the snapshot and gets no page on the release site.
- A PR builds the unversioned site only. After a change of the docs build or of the great-docs pin, run `gh workflow run docs.yml --ref <branch>`: it builds both versions and deploys nothing. The script fails the build when the reference of the release is empty or has a page that the checkout does not have.

The limits of the package are documented where a user meets them: in the `Notes` section of the docstring of the entry, and in those of `BlackJAXKernel`, `VI`, `keyed_minibatch` and `prior_and_likelihood` for what a family shares. A new limit goes there, not in the README. State the limit and what to do about it, in one or two sentences: no bold lead, and no log of the benchmark that found it.

### Developing example notebooks

New example notebooks go in `docs/examples/`. The `.qmd` wrapper pages are generated at build time by `scripts/build_docs.py` into the gitignored `docs/example_pages/`, which is the `dir` of the Examples section in `great-docs.yml`; never point that section at `docs/examples/` itself, because great-docs publishes every notebook in a section's `dir` and would then show each example twice.

Author notebooks with [jupytext](https://jupytext.readthedocs.io/) as a `py:percent` script, not by editing the `.ipynb` JSON: write `docs/examples/<name>.py` with `# %%` cell markers, then convert and execute it in one step with `uv run jupytext --to notebook --execute docs/examples/<name>.py`. Only the `.ipynb` is committed: delete the `.py` afterward. The committed notebook stores its outputs, so the docs build never re-executes it.

Each notebook feeds the card grid on the Examples index page: set a short plain-text `description` in the notebook-level metadata (no Markdown, LaTeX or HTML special characters), and tag the code cell whose figure is the card thumbnail with a `thumbnail` cell tag. A jupytext round trip keeps the `description` only when the notebook metadata carries `jupytext.notebook_metadata_filter: description`, and keeps cell tags unless `cell_metadata_filter: -all` is set. **The thumbnail is a single landscape panel, about twice as wide as tall** (`figsize=(12, 6)`). The docs build fails for a notebook without a description or without a tagged figure.

In a notebook, call `numpyro.set_host_device_count(n)` before `import blackjax` and `import blackro`: BlackJAX starts the JAX backend at import, and the call has no effect after that.

`numpyro.render_model` needs the `graphviz` package of the `dev` extra and the Graphviz system binary (`dot`), which is a separate install like Quarto. The `notebooks` job of CI installs it.

### Example notebook style

These conventions apply to every example notebook under `docs/examples/`; `getting_started.ipynb` is the reference implementation. The [Writing](#writing) rules below apply to every markdown cell.

#### Storyline

- One idea per section, in the order a reader needs it: data, the model (specification, priors, the model function), fitting, diagnostics, results, discussion. A reader must be able to follow the notebook top to bottom without jumping ahead.
- **Every figure and every table gets a takeaway**, in a markdown cell right after it: what the reader should see, with the concrete numbers read off the output. The markdown cell before a figure says what is plotted; the one after says what it means.
- Every number in the prose is read from the executed outputs of the same run. After re-executing, re-read the outputs and patch the prose.

#### Model specification

- Write the model as display math (`$$ \begin{align*} ... \end{align*} $$`) with a short definition of every symbol, then list every prior as display math, one line per prior, followed by a paragraph of intuition: what the scale means on the scale of the data and why it is wide or tight.

#### Helpers and code layout

- Define every function and constant in the code cell of its first use or in the code cell right before it, never in a block of definitions at the top.
- Every `for` loop has a blank line before and after it, at every indentation level (the only exception is a loop that is the first statement of a block).
- **No `print` in notebook code cells.** Show the information in a figure instead: the divergence count of an MCMC fit goes in the title of its diagnostic plot, a shape goes in a code comment, and a check that the prose does not quote is an `assert`. Do not use `%%time`, `%time` or `%timeit` either.
- Separate the steps of a cell with blank lines and a one-line comment per step; comment array code shape by shape (`# (n_obs,)`).
- One topic per cell. No dead code: no variable that is never used, no unused import.
- Do not use `plt.show()`.
- Do not store environment warnings in the outputs. Filter them with `warnings.filterwarnings` in the setup cell, and pass `progress_bar=False` to `MCMC`.

#### Figures and tables

- Prefer a figure to a table. Put the summary numbers that the prose quotes on the figure they describe (title, legend label, annotation). Keep a table only for a value the prose quotes that no figure fits, and show it as the last expression of the cell.
- Legends never overlap the plot and are never smaller than the default font (no `fontsize` below 10). Put legends outside the axes: `ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))`.
- A legend lists every band it shows.
- Multi-panel figures use `layout="constrained"` and a bold `suptitle`.

#### Notebook prose

- Link to other example notebooks and to the API reference with relative paths: `<example>.html` for another example and `../../reference/<entry>.html` for a reference page. Do not use absolute `https://juanitorduz.github.io/blackro/` URLs: they do not follow a PR preview.
- When a decision was tested (a parameter changed, a sampler swapped), state the measured effect in one sentence, not an opinion.

## Writing

### Storyline and clarity

These patterns apply to every markdown cell, to docstrings and to PR descriptions.

- **Connected story, not patched sentences.** Each section opens with what it does and why the reader needs it, and closes with the step that leads to the next one.
- **Open with the point, explicitly.** No question headlines, slogans or abrupt verbs as openers.
- **Define before use.** Define every symbol, term and concept before its first use. One symbol per meaning. Write a new concept in bold where it is defined.
- **One idea per sentence.** Split a sentence that carries several numbers or several clauses. Put formulas in display math, not packed inline.
- **Bullets for lists.** Results, comparisons, steps and reasons go in bullet points, and the items keep the same order everywhere.
- **Explain, do not assert.** Give the intuition or the derivation behind a claim, and cite a reference for a result that the text does not derive.
- **Plain words.** Spell out private shorthand; prefer standard statistical terms.
- **Read a figure, do not describe its construction.** Say why the figure is there and what it shows.
- **Cut what carries no information:** sentences that hedge without content, and details the reader does not need for the next step.
- **Name sections in italics** when the text refers to them, for example *The model*.

### No em-dashes

Do not use em-dashes (`—`) in any prose. Use the most natural alternative for the grammatical role the dash was playing: a colon for an explanation or expansion, a comma (or pair of commas) for a parenthetical aside, parentheses for a softer aside, a semicolon for a closely-related independent clause, or a full stop to start a new sentence.

### No hard line breaks in prose

When writing text files (`.txt`, `.md`, `.qmd`, and similar), do **not** wrap prose at a fixed column. Write each paragraph as a single long line and let the editor or renderer handle visual wrapping.

- Yes: one line per paragraph, one line per bullet.
- No: inserting newlines every 80 (or 100, or any other) characters inside a paragraph.

Exceptions: code blocks, tables, YAML front matter, and anything where the newline is semantically meaningful (for example markdown lists): keep those formatted normally. Docstrings and code comments follow the 99-character line length of the code.

### Latex Formulas

Use explicit name distributions like $\text{Normal}(\mu, \sigma)$ instead of $\mathcal{N}(\mu, \sigma)$.

### HDI Bands

- Use latex format r"$94\%$ HDI" instead of "94% HDI" for matplotlib plots.
- In the text, also use LaTex like $94\%$ HDI instead of "94% HDI".

### Percentages

In notebook prose, write every percentage as LaTeX, for example $30\%$, not as `30%` in a code span or as plain text.

### American English spelling

Use American English spelling. Do not use British English spelling.

### Technical Writing

Work on using Language ASD-STE100 simplified technical english.

## Commands

See the Makefile for the full workflow.

```bash
# Install dependencies
uv sync --extra all
# Run pre-commit hooks
prek run --all-files
# Lint and format
uv run ruff check . && uv run ruff format --check .
# Type check
uv run ty check
# Run tests (single precision, then double precision)
uv run pytest -n auto
JAX_ENABLE_X64=1 uv run pytest -n auto
# Run the example notebooks
make notebooks
# Build the documentation site (output in great-docs/_site/)
make docs
# Preview the documentation locally with live reload
make docs-preview
```

A release is a GitHub Release whose tag is the bare version in `pyproject.toml` (`0.1.0`, no `v`): the `release` workflow builds the distributions, checks that `blackro.__version__` equals the tag, and publishes to TestPyPI and then to PyPI with trusted publishing. The trusted publisher on TestPyPI is registered without an environment, and the one on PyPI with the environment `release`.
