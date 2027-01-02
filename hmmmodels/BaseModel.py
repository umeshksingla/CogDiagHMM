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
    tol over `patience` iterations. With tol=None, runs all num_iters iterations.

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
    # EM settings shared by every HMM class (see fit_em_converged)
    em_num_iters = 1000   # cap on EM iterations
    em_tol = 1e-4         # stop once the log probability per time step rises by no more than this...
    em_patience = 5       # ...over this many iterations

    def __init__(self, **kwargs):
        self.fit_success = False
        self.fit_converged = None   # set by _fit_em; stays None for models not fit by EM

    def _fit_em(self, init_params, props, emissions, inputs):
        """Fit self.hmm by EM until it converges or reaches em_num_iters, and record which."""
        params, lps = fit_em_converged(self.hmm, init_params, props, emissions, inputs,
                                       num_iters=self.em_num_iters, tol=self.em_tol, patience=self.em_patience)
        self.fit_converged = len(lps) < self.em_num_iters and bool(np.isfinite(lps[-1]))
        print(f"EM {'converged' if self.fit_converged else 'did not converge'} after {len(lps)} iterations")
        return params, lps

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
        if checkpoint["model_class"] in MODEL_REGISTRY:
            model_cls = MODEL_REGISTRY[checkpoint["model_class"]]
        else:  # models outside hmmmodels; imported only when needed, since they need dynamax's SLDS
            from ldsmodels import MODEL_REGISTRY as LDS_MODEL_REGISTRY
            model_cls = LDS_MODEL_REGISTRY[checkpoint["model_class"]]
        model = model_cls(**checkpoint["model_kwargs"])
        model.learned_params = checkpoint["learned_params"]
        model.learned_lps = checkpoint["learned_lps"]
        return model
