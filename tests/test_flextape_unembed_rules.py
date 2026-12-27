"""Check opt-in vocabulary rewrites on irregular shapes and live output gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import slap
from theseus.model.flextape.visitor import Visitor
from theseus.model.flextape.flextapes import unembed_projection as p
from theseus.model.flextape.flextapes import unembed_layout as m
from theseus.model.flextape.flextapes import unembed_softcap as c
from theseus.model.flextape.flextapes import unembed_loss as l
from theseus.model.flextape.flextapes import unembed_distribution as d
from theseus.model.loss import cross_entropy


def check(fn,rule,args,indices):
    """Require a real replacement and check the loss and every floating gradient."""
    raw=jax.make_jaxpr(fn)(*args)
    assert Visitor(rule).visit(raw) is not raw
    actual=slap(fn,default=False, tapes=[rule])
    expected=jax.value_and_grad(fn,indices)(*args)
    got=jax.jit(jax.value_and_grad(actual,indices))(*args)
    for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(got),strict=True):
        assert a.dtype==b.dtype
        np.testing.assert_allclose(a,b,rtol=1e-4,atol=2e-6)


def project(x,w,t):
    """Send gradients through both the original scores and the mean loss."""
    scores=x@w.T
    return 0.37*cross_entropy(scores,t)+scores[...,0].mean()


def capped(x,w,t):
    """Use a cap different from the default model and consume the scores too."""
    scores=7.5*jnp.tanh((x@w.T).astype(jnp.float32)/7.5)
    return 0.37*cross_entropy(scores,t)+scores[...,0].mean()


@pytest.mark.parametrize("rule",[
 p.AlignVocabulary,p.AlignTail,p.TrimNormalizer,p.RestoreProjection,p.RestoreWeightGradient,
 m.ReverseProjection,m.ReverseFeatures,m.ReverseWeights,m.ReverseBoth,m.HighestPrecision,
 m.WideFeatureGradient,m.SplitVocabulary,c.CapMaximum,c.BoundedSoftcap,c.TransformTarget,
 c.ReplayTransform,c.CapTargetAndMaximum,c.GroupScores,c.ReplayGroup,c.ReplayCappedProjection,c.ReplayBoundedProjection])
def test_projection(rule):
    """Check odd class counts, transformed logits and ignored labels."""
    x=jax.random.normal(jax.random.key(1),(2,5,4))
    w=jax.random.normal(jax.random.key(2),(13,4))
    t=jnp.array([[0,-1,6,4,8],[10,5,12,-1,2]])
    check(capped if issubclass(rule,c.TransformedProjection) else project,rule,(x,w,t),(0,1))


@pytest.mark.parametrize("rule",[p.AlignVocabulary,p.AlignTail,p.TrimNormalizer,p.RestoreProjection,p.RestoreWeightGradient])
def test_short_tail(rule):
    """Exercise a final group containing only one of the original rows."""
    x=jnp.ones((1,4097,2))
    w=jnp.arange(10,dtype=jnp.float32).reshape(5,2)/10
    t=jnp.full((1,4097),-1).at[0,-1].set(2)
    check(project,rule,(x,w,t),(0,1))


@pytest.mark.parametrize("rule",[l.TargetRelativeLoss,l.MaximumRelativeLoss,l.BlockLoss,l.SaveProbabilities,
 l.SaveNormalizer,l.SaveNumerator,l.SaveLossGradient,l.PenalizedLoss,l.CenteredPenalty,l.SavePenaltyGradient])
@pytest.mark.parametrize("ignored",[False,True])
def test_cross_entropy(rule,ignored):
    """Exercise partial vocabulary groups, including entirely ignored batches."""
    z=jax.random.normal(jax.random.key(4),(4,271))
    labels=jnp.array([-1,0,12,270])
    if ignored:
        labels=jnp.full_like(labels,-1)
    fn=l.PenalizedLoss.match if issubclass(rule,l.PenalizedLoss) else cross_entropy
    check(fn,rule,(z,labels),(0,))


@pytest.mark.parametrize("rule",[d.Entropy,d.SaveEntropyGradient,d.ReplayEntropy,d.Divergence,d.SaveDivergenceGradients,d.ReplayDivergence])
def test_distribution(rule):
    """Check per-row entropy and both gradients of a broadcast teacher distribution."""
    x=jax.random.normal(jax.random.key(3),(4,9))
    args=(x,x[:1]*0.25) if issubclass(rule,d.Divergence) else (x,)
    def loss(*values):
        """Give every probability distribution a different incoming derivative."""
        return (rule.match(*values)*jnp.arange(4)).sum()
    check(loss,rule,args,tuple(range(len(args))))


def test_unrecognized_cap():
    """A decreasing or unbounded transform must retain stable normalization."""
    def negative(x,w,t):
        """Make unshifted exponentials overflow if a softcap is falsely inferred."""
        return cross_entropy(-200*jnp.tanh((x@w.T)/2),t)
    args=(jnp.ones((4,3)),jnp.array([[-1.,0.,0.],[1.,0.,0.]]),jnp.zeros(4,jnp.int32))
    check(negative,c.BoundedSoftcap,args,(0,1))


@pytest.mark.parametrize("shape", [(), (3,), (2, 2, 3)])
def test_score_shapes(shape):
    """Preserve the original token axes and BF16 cotangents for live scores."""
    x = jnp.ones((*shape, 4), jnp.bfloat16)
    w = jnp.ones((11, 4), jnp.bfloat16)
    labels = jnp.full(shape, -1)
    rewritten = slap(project, default=False, tapes=[p.TrimNormalizer])
    expected = jax.value_and_grad(project, (0, 1))(x, w, labels)
    actual = jax.jit(jax.value_and_grad(rewritten, (0, 1)))(x, w, labels)
    for reference, value in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        assert reference.dtype == value.dtype
        np.testing.assert_array_equal(reference, value)
