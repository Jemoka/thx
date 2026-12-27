"""Check both the selected FlexTape and its gradients on small gated layers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import slap
from theseus.model.flextape.flextapes.gated_swiglu import ReplaySwiGLU, SwiGLUWithJVP
from theseus.model.flextape.flextapes.gated_power import PowerDown
from theseus.model.flextape.flextapes.gated_shared import LearnedScale, DotScaleDown,TiledScaleDown
from theseus.model.flextape.flextapes.gated_decode import ActiveExperts,BroadcastExperts,CastSelected


def check(monkeypatch,rule,fn,*args,tol=2e-6):
    """Count the actual replacements, then compare every floating-point pullback."""
    calls=[]
    run=rule.run
    def record(*values):
        """Count only rules that run while the function is staged."""
        calls.append(rule)
        return run(*values)
    monkeypatch.setattr(rule,"run",staticmethod(record))

    def evaluate(f):
        """Use distinct incoming derivatives so permutations are observable."""
        @jax.jit
        def step(*inputs):
            """Compile the forward pass and all its derivatives together."""
            y,pull=jax.vjp(f,*inputs)
            grad=jnp.linspace(-1,1,y.size,dtype=y.dtype).reshape(y.shape)
            return y,pull(grad)
        return jax.tree.map(lambda a:np.asarray(a,jnp.float32),step(*args))
    expected=evaluate(fn)
    actual=evaluate(slap(fn,default=False, tapes=[rule]))
    assert calls==[rule]
    for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(actual),strict=True):
        np.testing.assert_allclose(a,b,rtol=tol,atol=tol)


@pytest.mark.parametrize("rule",[ReplaySwiGLU,SwiGLUWithJVP])
@pytest.mark.parametrize("dtype",[jnp.float32,jnp.bfloat16])
def test_swiglu(monkeypatch,rule,dtype):
    """A gate and its second projection have independent derivatives."""
    x=jnp.arange(-5,5,dtype=dtype)
    check(monkeypatch,rule,lambda a,b:jax.nn.silu(a)*b,x,x[::-1],tol=0.02 if dtype==jnp.bfloat16 else 2e-6)


def test_forward_derivative():
    """Test the JVP including a tangent in each branch."""
    x=jnp.arange(-4,4,dtype=jnp.float32)
    args=(x,x[::-1])
    tangents=(x[::-1],x+1)
    for a,b in zip(jax.jvp(SwiGLUWithJVP.match,args,tangents),jax.jvp(SwiGLUWithJVP.run,args,tangents),strict=True):
        np.testing.assert_allclose(a,b,atol=1e-6)


def test_power_projection(monkeypatch):
    """Check rows on both sides of zero, including the zero slope at zero."""
    x=jnp.arange(-12,12,dtype=jnp.float32).reshape(2,3,4)
    w=jnp.arange(12,dtype=x.dtype).reshape(4,3)
    check(monkeypatch,PowerDown,lambda a,b:jax.nn.relu(a)**2@b,x,w)


@pytest.mark.parametrize("rule",[LearnedScale,DotScaleDown,TiledScaleDown])
def test_expert_weight(monkeypatch,rule):
    """Use 96 columns to exercise both stages of the tiled reduction."""
    h=jnp.sin(jnp.arange(20,dtype=jnp.float32)).reshape(5,4)
    w=jnp.cos(jnp.arange(384,dtype=jnp.float32)).reshape(4,96)
    logits_in=jnp.arange(-2,3,dtype=h.dtype)[:,None]
    def scale(logits,x,matrix):
        """Compute the output of a shared expert."""
        return jax.nn.sigmoid(logits.astype(jnp.float32)).astype(x.dtype)*(x@matrix)
    check(monkeypatch,rule,scale,logits_in,h,w,tol=1e-5)


@pytest.mark.parametrize("rule",[ActiveExperts,BroadcastExperts,CastSelected])
def test_decode(monkeypatch,rule):
    """Check selected matrices and output rows against the packed expert computation."""
    dtype=jnp.bfloat16 if rule is CastSelected else jnp.float32
    x=jnp.arange(6,dtype=dtype).reshape(2,1,3)/8
    scores=jnp.array([[2.,1.,3.,0.],[1.,2.,3.,0.]])
    g=jnp.arange(60,dtype=jnp.float32).reshape(4,3,5)/60
    def route(x,logits,g,u,d):
        """Choose two experts per row and normalize their router weights."""
        rates,idx=jax.lax.top_k(jax.nn.softmax(logits,axis=-1),2)
        rates=rates/rates.sum(-1,keepdims=True)
        return ActiveExperts.match(x,rates,idx,g.astype(x.dtype),u.astype(x.dtype),d.astype(x.dtype))
    check(monkeypatch,rule,route,x,scores,g,g[::-1],g.swapaxes(-1,-2),tol=.01 if dtype==jnp.bfloat16 else 2e-6)


@pytest.mark.parametrize("rule",[ActiveExperts,BroadcastExperts,CastSelected])
def test_capacity_overflow(rule):
    """Each expert keeps its earliest assignments when the same ID appears twice."""
    dtype=jnp.bfloat16 if rule is CastSelected else jnp.float32
    x=jnp.asarray([[[1.,2.]],[[3.,4.]]],dtype)
    ids=jnp.array([[0,0],[0,1]],jnp.int32)
    rates=jnp.array([[.25,.75],[.5,.5]])
    eye=jnp.broadcast_to(jnp.eye(2),(2,2,2))
    # Expert zero fills both slots with the first token. Only expert one
    # contributes to the second token.
    result=rule.run(x,rates,ids,eye,eye,eye)
    expected=jax.nn.silu(x)*x
    expected=expected.at[1].multiply(.5)
    np.testing.assert_allclose(np.asarray(result,jnp.float32),np.asarray(expected,jnp.float32),rtol=.01 if dtype==jnp.bfloat16 else 1e-6)
