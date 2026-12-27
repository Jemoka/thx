"""Interleave time, height and width without scattering into the angle array."""

import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape
from theseus.model.layers.mrope import MRotaryPosEncoding
from ..rope import Graph, Inputs, Rotation


class Interleave(FlexTape):
    r"""Match complete time-height-width triples followed by any remaining time angles.

    A token from a video has a time $t$, a vertical position $h$
    and a horizontal position $w$. The model needs one angle per
    feature pair. It uses each group of three frequencies in $f$
    for time, height and width in that order. The $n$ frequencies
    start at index zero, and $j$ counts complete groups.

    $$
    (\theta_{3j},\theta_{3j+1},\theta_{3j+2})
    =(t f_{3j},h f_{3j+1},w f_{3j+2}),\qquad 0\le j<\lfloor n/3\rfloor
    $$

    Any frequencies left over use time. The usual code computes angles
    for all three coordinates at every frequency, starts with the time
    angles and overwrites selected entries with height and width angles.
    The alternatives below avoid those writes. They leave models with
    different coordinate orders alone.

    References:
        [Qwen3-VL, §2.1](https://arxiv.org/pdf/2511.21631) describes interleaved MRoPE.
        theseus.model.layers.mrope.MRotaryPosEncoding defines the section lengths.
    """

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Try only three-coordinate positions paired with frequency vectors.

        Args:
            producers: Operations in the original program.

        Yields:
            Coordinates and inverse frequencies to try.
        """
        types = Rotation._arrays(producers)
        for pos in types:
            if pos.ndim != 3 or pos.shape[0] != 3:
                continue
            for freq in types:
                if (
                    freq.ndim == 1
                    and freq.size >= 3
                    and jnp.issubdtype(freq.dtype, jnp.floating)
                ):
                    yield pos, freq

    @staticmethod
    def match(pos: Array, freq: Array) -> Array:
        """Find the two indexed updates that interleave spatial angles.

        Args:
            pos: Time, height and width shaped [3, batch, tokens].
            freq: Radians per unit of position for each feature pair.

        Returns:
            One angle per token and feature pair.
        """
        n = freq.size // 3
        encoder = MRotaryPosEncoding(
            2 * freq.size, mrope_section=(freq.size - 2 * n, n, n)
        )
        positions = (pos + 0).astype(freq.dtype)
        return encoder._interleave_mrope(
            positions[..., None] * freq[None, None, None, :]
        )

    @staticmethod
    def _channel(freq: Array) -> Array:
        """Use time for all slots after the last complete triple."""
        index = jnp.arange(freq.size)
        return jnp.where(index < freq.size // 3 * 3, index % 3, 0)


class GatherCoordinates(Interleave):
    r"""Choose a coordinate for each frequency by indexing the three channels.

    The model needs just one coordinate per frequency to calculate
    each angle. For a given token, $p$ holds time, height and width
    at indices 0, 1 and 2. Of the $n$ frequencies in $f$, the first
    $m$ form complete groups of three. The index $c_i$ picks the
    coordinate for frequency $i$.

    $$
    m=3\lfloor n/3\rfloor,\qquad
    c_i=\begin{cases}i\bmod 3&i<m\\0&i\ge m\end{cases},
    \qquad \theta_i=p_{c_i} f_i
    $$

    The original calculation starts with the angles for time and
    replaces some with angles for height and width. This FlexTape
    looks up the coordinate first, then multiplies it by the frequency
    once. It still needs an array of indices, one per frequency.

    References:
        [Qwen3-VL, §2.1](https://arxiv.org/pdf/2511.21631) explains the interleaving.
        theseus.model.layers.mrope.MRotaryPosEncoding defines the indexed updates.
    """

    @staticmethod
    def run(pos: Array, freq: Array) -> Array:
        """Gather coordinates before multiplying by the frequencies.

        Args:
            pos: Time, height and width per token.
            freq: Radians per unit of position.

        Returns:
            Interleaved rotary angles.
        """
        selected = jnp.take(
            jnp.moveaxis(pos, 0, -1), Interleave._channel(freq), axis=-1
        )
        return selected.astype(freq.dtype) * freq


class SelectCoordinates(Interleave):
    r"""Select one coordinate per angle before converting positions to floating point.

    A token has three coordinates, time $t$, height $h$ and width $w$.
    The usual code multiplies all three by each frequency $f_i$, even
    though only one of the products becomes the angle $\theta_i$.
    This FlexTape chooses the coordinate $p_i$ first. Indices start
    at zero and $m$ counts the frequencies in complete groups of three.

    $$
    p_i=\begin{cases}
    h&i<m\ \text{and}\ i\bmod 3=1\\
    w&i<m\ \text{and}\ i\bmod 3=2\\
    t&\text{otherwise}
    \end{cases}
    \qquad \theta_i=p_i f_i
    $$

    Two conditions identify where height and width belong. All
    other entries use time, including any after the last complete
    group. JAX can convert just the chosen coordinates to floating
    point and multiply once per angle. It still has to evaluate the
    selection conditions for every frequency.

    References:
        [Qwen3-VL, §2.1](https://arxiv.org/pdf/2511.21631) explains the interleaving.
        theseus.model.layers.mrope.MRotaryPosEncoding defines the indexed updates.
    """

    @staticmethod
    def run(pos: Array, freq: Array) -> Array:
        """Select height or width where they replace time.

        Args:
            pos: Time, height and width per token.
            freq: Radians per unit of position.

        Returns:
            Interleaved rotary angles.
        """
        t, h, w = jnp.unstack(pos, axis=0)
        channel = Interleave._channel(freq)
        chosen = jnp.where(
            channel == 1,
            h[..., None],
            jnp.where(channel == 2, w[..., None], t[..., None]),
        )
        return chosen.astype(freq.dtype) * freq


class RepeatCoordinates(Interleave):
    r"""Repeat each triple of coordinates and append time for leftover pairs.

    A token's time $t$, height $h$ and width $w$ always appear in
    the same order within a complete group of three frequencies.
    This FlexTape repeats that pattern and fills any remaining
    positions with time. For example, five frequencies give one
    complete group and two extra time angles.

    $$
    \theta=(t,h,w,t,t)\odot(f_0,f_1,f_2,f_3,f_4).
    $$

    The symbol $\odot$ multiplies matching entries. This arrangement
    lets JAX calculate just the angles it needs without first looking
    up a coordinate for every frequency or overwriting any angles.
    If JAX stores the repeated coordinates in their own array, the
    extra memory can offset the saving.

    References:
        [Qwen3-VL, §2.1](https://arxiv.org/pdf/2511.21631) explains the interleaving.
        theseus.model.layers.mrope.MRotaryPosEncoding defines the indexed updates.
    """

    @staticmethod
    def run(pos: Array, freq: Array) -> Array:
        """Repeat the three coordinates before computing angles.

        Args:
            pos: Time, height and width per token.
            freq: Radians per unit of position.

        Returns:
            Interleaved rotary angles.
        """
        groups = jnp.moveaxis(pos, 0, -1)
        n, tail = divmod(freq.size, 3)
        extra = jnp.broadcast_to(groups[..., :1], (*groups.shape[:-1], tail))
        return (
            jnp.concatenate((jnp.tile(groups, (1, 1, n)), extra), -1).astype(freq.dtype)
            * freq
        )


class SelectAngles(Interleave):
    r"""Select angles after multiplying every coordinate by every frequency.

    The model first multiplies each token's time $t$, height $h$ and
    width $w$ by all the frequencies in $f$. The results are the three
    angle arrays $T$, $H$ and $W$. The usual code copies selected
    entries from $H$ and $W$ into $T$.

    $$
    T=t f,\quad H=h f,\quad W=w f,\qquad
    \theta_i=\begin{cases}
    H_i&i<m\ \text{and}\ i\bmod 3=1\\
    W_i&i<m\ \text{and}\ i\bmod 3=2\\
    T_i&\text{otherwise}
    \end{cases}
    $$

    This FlexTape chooses among the three candidates at each index
    $i$, starting from zero. The first $m$ entries form complete
    groups of three. The rest use time. JAX may combine those choices
    with the multiplications, avoiding separate writes into $T$.
    The calculation still includes angles that the model discards.

    References:
        [Qwen3-VL, §2.1](https://arxiv.org/pdf/2511.21631) explains the interleaving.
        theseus.model.layers.mrope.MRotaryPosEncoding defines the indexed updates.
    """

    @staticmethod
    def run(pos: Array, freq: Array) -> Array:
        """Choose each angle from the three arrays of candidate values.

        Args:
            pos: Time, height and width per token.
            freq: Radians per unit of position.

        Returns:
            Interleaved rotary angles.
        """
        t, h, w = jnp.unstack(pos.astype(freq.dtype)[..., None] * freq, axis=0)
        i = jnp.arange(freq.size)
        full = i < freq.size // 3 * 3
        return jnp.where(full & (i % 3 == 1), h, jnp.where(full & (i % 3 == 2), w, t))


class StridedAngles(Interleave):
    r"""Multiply each coordinate by only its own frequencies.

    A video token has time $t$, height $h$ and width $w$. The usual
    code multiplies each coordinate by every frequency in $f$.
    This FlexTape divides the first $m$ frequencies into complete
    groups of three. The vector $F_r$ contains the frequency at
    offset $r$ in each group $j$, counting from zero.

    $$
    (F_r)_j=f_{3j+r},\quad 0\le j<m/3,\qquad
    \theta=\operatorname{concat}\big(
    \operatorname{interleave}(t F_0,h F_1,w F_2),t f_{m:}\big)
    $$

    The rule multiplies time by the first frequency in each group,
    height by the second and width by the third. It reads one angle
    from each result in turn and uses time for any frequencies left
    over. This avoids two unused products per frequency. Putting the
    angles back in order may still require a copy.

    References:
        [Qwen3-VL, §2.1](https://arxiv.org/pdf/2511.21631) explains the interleaving.
        theseus.model.layers.mrope.MRotaryPosEncoding defines the indexed updates.
    """

    @staticmethod
    def run(pos: Array, freq: Array) -> Array:
        """Read every third frequency and group the angles by token.

        Args:
            pos: Time, height and width per token.
            freq: Radians per unit of position.

        Returns:
            Interleaved rotary angles.
        """
        t, h, w = jnp.unstack(pos.astype(freq.dtype), axis=0)
        end = freq.size // 3 * 3
        groups = jnp.stack(
            (
                t[..., None] * freq[:end:3],
                h[..., None] * freq[1:end:3],
                w[..., None] * freq[2:end:3],
            ),
            axis=-1,
        )
        return jnp.concatenate(
            (groups.reshape(*t.shape, end), t[..., None] * freq[end:]), axis=-1
        )
