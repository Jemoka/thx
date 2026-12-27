# Image FlexTapes

These rules may be useful for vision-language models (VLMs). theseus does
not ship a VLM yet, so these rules are off by default. You can also use
stochastic depth in a text model.

| File | What the rules do |
| --- | --- |
| [Patches](patches.py) | Select visible image patches before projecting them. |
| [Restore](restore.py) | Put visible patches back in order and fill gaps with a mask token. |
| [Multimodal RoPE](rope_multiaxis.py) | Interleave rotation angles for time, height and width. |
| [Stochastic depth](stochastic_depth.py) | Skip the MLP for examples whose residual update was dropped. |

Pass a rule in `tapes` to add it to the defaults.
The example below selects the quarter of patches with the lowest scores.

```python
import jax.numpy as jnp

from theseus.model.flextape import slap
from theseus.model.flextape.flextapes.image.patches import UniquePatches

@slap(tapes=[UniquePatches])
def visible_patches(patches, scores):
    count = scores.shape[1] // 4
    indices = jnp.argsort(scores, axis=1)[:, :count]
    return patches[jnp.arange(patches.shape[0])[:, None], indices]
```
