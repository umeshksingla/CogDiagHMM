import inspect
from functools import partial

import numpy as np
import jax.numpy as jnp
from jax import jit, vmap
from fastprogress.fastprogress import progress_bar
from sklearn.metrics import r2_score

from dynamax.utils.utils import ensure_array_has_batch_dim


def fit_em_converged(hmm, params, props, emissions, inputs=None, num_iters=50, verbose=True, tol=None, patience=5):
    """Run EM on a dynamax model like hmm.fit_em, but stop once it has converged.

    With tol set, stops when the log probability per time step has not risen by more than
    tol over `patience` iterations. A NaN never counts as a rise, so a diverging fit stops the
    same way and ends with NaN parameters. With tol=None, runs all num_iters iterations.

    Returns the parameters after the last M-step and the log probabilities, each for the
    parameters going into that iteration's M-step, as hmm.fit_em does.
    """
    batch_emissions = ensure_array_has_batch_dim(emissions, hmm.emission_shape)
    batch_inputs = ensure_array_has_batch_dim(inputs, hmm.inputs_shape)
    n_frames = batch_emissions.shape[0] * batch_emissions.shape[1]

    @jit
    def em_step(params, m_step_state):
        batch_stats, lls = vmap(partial(hmm.e_step, params))(batch_emissions, batch_inputs)
        lp = hmm.log_prior(params) + lls.sum()
        params, m_step_state = hmm.m_step(params, props, batch_stats, m_step_state)
        return params, m_step_state, lp

    log_probs = []
    best, since_best = -np.inf, 0
    m_step_state = hmm.initialize_m_step_state(params, props)
    for _ in (progress_bar(range(num_iters)) if verbose else range(num_iters)):
        params, m_step_state, lp = em_step(params, m_step_state)
        log_probs.append(lp)
        if tol is not None:
            lp_per_frame = float(lp) / n_frames
            if lp_per_frame > best + tol:
                best, since_best = lp_per_frame, 0
            else:
                since_best += 1
                if since_best >= patience:
                    break
    return params, jnp.array(log_probs)


class BaseModel:
    def __init__(self, **kwargs):
        self.fit_success = False

    def r2score(self, y_trues, y_preds):
        y_preds = np.concatenate(y_preds, axis=0)
        y_trues = np.concatenate(y_trues, axis=0)
        r = r2_score(y_trues, y_preds, multioutput='variance_weighted')
        return r

    def _get_model_kwargs(self):
        sig = inspect.signature(self.__class__.__init__)
        return {
            name: getattr(self, name)
            for name in sig.parameters
            if name != "self"
        }

    def save(self):
        checkpoint = {
            "model_class": self.__class__.__name__,
            "learned_params": self.learned_params,
            "learned_lps": self.learned_lps,
            "model_kwargs": self._get_model_kwargs(),
        }
        return checkpoint

    @staticmethod
    def load(checkpoint):
        from . import MODEL_REGISTRY
        model_cls = MODEL_REGISTRY[checkpoint["model_class"]]
        model = model_cls(**checkpoint["model_kwargs"])
        model.learned_params = checkpoint["learned_params"]
        model.learned_lps = checkpoint["learned_lps"]
        return model
