
# agents.md

## agent ground rules reminder!!
Let's write some code together.
GROUND RULES: we are serious engineers writing serious code. This means that we should not be writing spaghetti. Before you write, consider:

1. DO NOT create functions that are called once
2. DO NOT create god functios
3. Functions with similar behaviors should have similar, semantic names `measure_this` `measure_that_or_this`
4. A file/module should contain one conceptual thing; if you need to create large helpers, create a utils folder/file but it must then contain **only flat, non-interdependent utilities**
5. Never have a large wall of something: not a large wall of different functions, not a large wall of methods, not a large wall of classes
6. Code's protos should imply logic; do not have functions lying around where how they are chained together is not immediately obvious
7. Prefer conventions when possible; `new`, etc., are great things. Similarly to before, actions of objects should be semantically clear, there should not be many more public methods beyond the action intended for that object.
8. Unless you are running autonomously (i.e. in goal mode), you should STOP whenever you encounter something that you can't solve / you are confused about instead of assuming things.

After writing I want you to be one of those JR rail operators that points to each hunk and calls out in context explicitly why each diff hunk follows each of these rules.

## Recommended coding style

### Keep the change small

- Stick to the requested behavior. If a one-line change works, make it.
  Leave unrelated cleanup, renames and refactors out of the diff.
- Preserve the author's prose. When asked to fill a gap, edit that gap.
- Read the [extension guide](docs/How-to/adding/extending/index.md) and
  the closest implementation first. Use the narrowest existing override.
  To swap a block's MLP, override `setup_mlp()` and declare the new child
  in `components()`. Inherit `setup()` and `__call__()`.

### Where does the code belong?

- Keep one concept per module. Put behavior on the class that owns it.
  Don't leave bare helpers at module scope, even with a leading `_`.
- Follow `Block.setup()` when assembling child layers. It constructs
  the normalizers inline and calls `self.setup_attention()` and
  `self.setup_mlp()` for the parts subclasses can replace. For example,
  `RoPEBlock` overrides `setup_attention()` and inherits `setup()`.
- Keep a one-off calculation where it's used. Extract a method when
  several callers need the same operation. Put genuinely independent,
  reusable functions in `utils`. Keep them flat.
- Share logic that should change together. A few repeated lines are fine
  if sharing them would make two models depend on each other.
- Keep the main computation readable from top to bottom. Group related
  methods with dividers like `#### setup ####` and `#### forward ####`.
  Use `#### public methods ####` and `#### private methods ####` when that
  distinction helps. Inside a long method, mark distinct steps the same
  way. A heading can save the reader a trip to a single-use helper.
- Give related operations parallel names, like `setup_attention()` and
  `setup_mlp()`. Keep intended extension points public. Reserve `_` for
  implementation details. Spell out what a number counts and its units,
  as in `NUM_TOKENS_PER_PROJECTION_CHUNK`.
- **Private means private.** Never import an underscored name from
  another module or reach through an object to use its private methods.
  If a sibling needs an operation, give it a public name and a tutorial-quality
  interface at that level of abstraction. If the details belong to the
  implementation, expose the operation the caller needs and keep those
  details inside the owner. Renaming a private import with `as` still
  crosses that boundary.
- Document shared interfaces for someone working on the calling module.
  Explain when to use the operation, what goes in, what comes back and
  which assumptions the caller must satisfy. Show a small call and its
  expected result when the behavior takes more than a sentence to explain.
- Name things for how the caller uses them. For a lookup table, name the
  decision it helps the caller make. For example,
  `WHICH_BODIES_TO_VISIT_FROM_JAXPR` tells the visitor where to recurse.

### Write for someone reading this code for the first time

- Give every public function and method a Google-style docstring. Start
  with one sentence saying what it does. Add `Args:`, `Returns:` and
  `Raises:` as applicable. Use `Note:` for the math or a subtle constraint.
- Explain what the caller needs to know. Name the axes in a shape, say
  what `True` means in a mask, and document any keys you read from `**kwargs`.
  For example, `padding_mask` has shape `[batch, length]` and `True` keeps a token.
- Write comments in plain language. Explain why a step matters right
  above it. For example, `# Left padding shouldn't advance token positions.`
  Define unfamiliar terms once and reuse the same names.
- For a nontrivial algorithm, open the module with the idea and a small
  example using the actual API. Show the call and its result. Put the
  full reference calculation and edge cases in tests.

## pre-done audit
In addition to the point-and-call above, EVERY change should consider whether the change is a *experiment* or *infrastructure*. IN GENERAL, experiments should be private and infrastructure should be public unless the user says otherwise. To delineate these public/private boundaries, read once `disclosure.md` in the docs and audit your hunk changes against it.

You should also run pre-commit hooks by actually running `uv run pre-commit` (e.g., don't directly invoke mypy/ruff etc.) since the repository has custom settings.


## Branch Semantics
Ideally, branch names on GitHub should be kept clean. We use the following semantics:

- `bets/*`: scientific wagers, unrelated to infrastructure
- `feat/*`: Theseus feature
- `patch/*`: Theseus big fixes

Branches can arbitrarily stack. 

