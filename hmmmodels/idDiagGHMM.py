import numpy as np
import jax.random as jr

from dynamax.hidden_markov_model.models.input_driven_diagonal_gaussian_hmm import InputDrivenDiagonalGaussianHMM
from hmmmodels.idGHMM import IDGHMM
from hmmmodels.DiagGHMM import DiagGHMM


class IDDiagGHMM(IDGHMM):
    """IDGHMM with a diagonal emission covariance for each state.

    Initialized from a DiagGHMM fit, as IDGHMM is from a GHMM fit.
    """
    prefix = 'iddgHMM'

    def __init__(self, num_states, input_dim, emission_dim, seed=0, task_config=None):
        super().__init__(num_states, input_dim, emission_dim, seed, task_config)
        self.hmm = InputDrivenDiagonalGaussianHMM(self.num_states, self.input_dim, self.emission_dim)

    def fit(self, emissions, inputs, true_states=None):
        print(f'--- Begin fitting {self.__class__.__name__} ---')
        key = jr.PRNGKey(self.seed)

        dghmm = DiagGHMM(self.num_states, self.emission_dim, self.seed)
        dghmm.fit(emissions, inputs, true_states)

        init_params, props = self.hmm.initialize(key=key,
                                                 emission_means=dghmm.learned_params.emissions.means,
                                                 emission_scale_diags=dghmm.learned_params.emissions.scale_diags,
                                                 )
        self.learned_params, self.learned_lps = self.hmm.fit_em(init_params, props, emissions=emissions, inputs=inputs, num_iters=50)
        self.fit_success = ~np.any(np.isnan(self.learned_params.transitions.weights))
        print(f"\n--- {self.__class__.__name__} Training Finished --- (SUCCESS={self.fit_success})")
        return
