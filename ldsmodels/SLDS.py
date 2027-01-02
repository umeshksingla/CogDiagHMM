import numpy as np
import jax
import jax.random as jr

from dynamax.slds import GaussianSLDS
from hmmmodels.BaseModel import BaseModel


class SLDS(BaseModel):
    """Switching linear dynamical system (SLDS), built on dynamax's GaussianSLDS.

    A discrete state follows a Markov chain with a fixed transition matrix, as in a Gaussian HMM. Each discrete
    state has its own linear Gaussian dynamics for a continuous latent state of size latent_dim, and the emissions
    are a linear readout of the continuous state, shared by all discrete states, with diagonal Gaussian noise.
    There are no inputs yet.

    Fit with Laplace-EM, starting from PCA and an autoregressive HMM on the PCA'd emissions. The posterior over
    the states is approximate, so the log probabilities here (learned_lps, get_data_logprob) are evidence lower
    bounds (ELBOs) on the log likelihood, and the posterior is a smoothed one: it uses the whole sequence.
    """
    prefix = 'slds'
    em_num_iters = 200  # Laplace-EM runs every iteration (no early stop), and each costs more than an HMM's
    posterior_num_iters = 50  # posterior updates when scoring data with the fitted parameters

    def __init__(self, num_states, latent_dim, emission_dim, seed=0, task_config=None):
        self.seed = seed
        self.num_states = num_states
        self.latent_dim = latent_dim
        self.emission_dim = emission_dim
        self.task_config = task_config
        self.slds = GaussianSLDS(num_states, latent_dim, emission_dim, damping=0.0)
        self.learned_params = None
        self.learned_lps = None
        super().__init__()

    def fit(self, emissions, inputs=None, true_states=None):
        print(f'--- Begin fitting {self.__class__.__name__} (seed {self.seed})---')
        key_init, key_fit = jr.split(jr.PRNGKey(self.seed))
        init_params, props = self.slds.initialize(key_init, method='pca_arhmm', emissions=emissions)
        self.learned_params, elbos = self.slds.fit_em(init_params, props, emissions, num_iters=self.em_num_iters,
                                                      key=key_fit, verbose=False)
        self.learned_lps = np.asarray(elbos)

        # Converged if the ELBO per time step rose by no more than em_tol over the last em_patience iterations,
        # the rule BaseModel._fit_em stops on
        n_frames = np.asarray(emissions).reshape(-1, self.emission_dim).shape[0]
        lps, p = self.learned_lps, self.em_patience
        gain = (np.max(lps[-p:]) - np.max(lps[:-p])) / n_frames
        self.fit_success = bool(np.all(np.isfinite(lps)))
        self.fit_converged = self.fit_success and gain <= self.em_tol
        print(f"Laplace-EM {'converged' if self.fit_converged else 'did not converge'} in {len(lps)} iterations")
        print(f"\n--- {self.__class__.__name__} Training Finished --- (SUCCESS={self.fit_success})")
        return

    def posterior(self, emissions, inputs=None):
        """Approximate posterior over the discrete and continuous states of each sequence, under the fitted
        parameters, and its ELBO summed over sequences."""
        posterior, elbos = self.slds.approximate_posterior(self.learned_params, emissions,
                                                           num_iters=self.posterior_num_iters)
        return posterior, elbos[-1]

    def predict_soft(self, emissions, inputs=None, probs_type='smoothed'):
        """Expected emissions under the posterior: the readout of the posterior mean of the continuous state."""
        if probs_type != 'smoothed':
            raise NotImplementedError("The SLDS posterior uses the whole sequence: only probs_type='smoothed' is available")
        posterior, _ = self.posterior(emissions)
        return np.asarray(jax.vmap(lambda post: self.slds.expected_emissions(self.learned_params, post))(posterior))

    def get_state_probs(self, emissions, inputs=None):
        """Posterior probabilities of the discrete states, (batch, time, num_states)."""
        posterior, _ = self.posterior(emissions)
        return np.asarray(posterior.discrete.smoothed_probs)

    def get_latents(self, emissions, inputs=None):
        """Posterior means of the continuous states, (batch, time, latent_dim)."""
        posterior, _ = self.posterior(emissions)
        return np.asarray(posterior.continuous.smoothed_means)

    def viterbi_state_seq(self, emissions, inputs=None):
        """Most likely discrete states of each sequence, given the posterior means of the continuous states."""
        posterior, _ = self.posterior(emissions)
        return np.asarray(jax.vmap(lambda y, post: self.slds.most_likely_states(self.learned_params, y, post))(
            np.asarray(emissions), posterior))

    def get_data_logprob(self, emissions, inputs=None):
        """ELBO of the data under the fitted parameters: a lower bound on its log likelihood."""
        _, elbo = self.posterior(emissions)
        return float(elbo)
