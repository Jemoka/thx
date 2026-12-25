# Choose an Attention Backend

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

[`dwim()`](../../../../Reference/model/attention/dwim.md) selects the
[backend](backend.md) for a call. A layer passes its
`architecture/attention/backend` setting as `backend`.

1. An explicit `backend` wins.
2. `auto` checks the environment variable `THESEUS_ATTN_BACKEND`.
3. If neither specifies a backend, Theseus chooses automatically.

[Compare backends and tuning settings](../../../../Design/attention-backends.md).

## Register a backend

Start with [`CpuXla`](backend.md#extension-example).
Edit `theseus/model/attention/dwim.py`.
Add a branch for the explicit name `backend="cpu_xla"`.

```diff
+from .backend.cpu import CpuXla

     if requested == "pallas":
         candidates = (JaxTPU, JaxHopper)
+    elif requested == "cpu_xla":
+        candidates = (CpuXla,)
     elif requested == "jax_tpu":
```

This handles explicit requests only.
Add `CpuXla` to `Core.components()` in `core/base.py` for configuration.
For automatic selection, add a rule under `requested == "auto"`.
Check the chip and `CpuXla.supports(inputs)` before choosing it.

Unsupported named requests warn and use `Builtin`.
Passing an instance instead makes `dwim` raise an error.

## Check registration

Restart Python and run this on a CPU.
Check that the log names `cpu_xla`.
Compare the result with `reference`.

```python
import jax.numpy as jnp
import numpy as np

from theseus.model.attention import dwim
from theseus.model.attention.backend.base import Inputs
from theseus.model.attention.mask import Causal

q = k = v = jnp.arange(64, dtype=jnp.float32).reshape(1, 4, 2, 8) / 64
inputs = Inputs.new(q, k, v, mask=Causal())
actual = dwim(inputs, backend="cpu_xla")
expected = dwim(inputs, backend="reference")
np.testing.assert_allclose(actual, expected, atol=1e-6)
```

Use `dwim` on one device.
[`Core.attend`](core.md) splits work across devices.
