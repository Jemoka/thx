# theseus attentionx

<img width="1416" height="632" alt="image-8" src="https://github.com/user-attachments/assets/5b7bb8ed-2885-4ee1-8b91-34780e3bad2d" />

Yk how attention is cool and we should use it? theseus attentionx (`theseus.model.attention`) is theseus' ~~high~~ mid performance attention infrastructure.

Its meant to be flexible and cool and all that. If you don't want to know what you are doing just write:

```
from theseus.config import configure
from theseus.model.attention import SelfAttention

layer = configure(SelfAttention)
y = layer(x)
```

Wow. It has other features[^1]. Some of them you can even read in [the docs](https://theseus.jemoka.com/How-to/adding/extending/attention/). Among them:

- kernels (zoom)
- inline score modifications (e.g., ALiBi) (nyoom)
- flexible embedding hooks

[^1]: citation needed
