import numpy as np
import jax.random as jr

from dynamax.hidden_markov_model.models.input_driven_shared_cov_gaussian_hmm import InputDrivenSharedCovarianceGaussianHMM
from hmmmodels.idGHMM import IDGHMM
from hmmmodels.SharedCovGHMM import SharedCovGHMM


class IDSharedCovGHMM(IDGHMM):
    """IDGHMM whose states share one emission covariance.

    Initialized from a SharedCovGHMM fit, as IDGHMM is from a GHMM fit.
    """
    prefix = 'idscgHMM'

    def __init__(self, num_states, input_dim, emission_dim, seed=0, task_config=None):
        super().__init__(num_states, input_dim, emission_dim, seed, task_config)
        self.hmm = InputDrivenSharedCovarianceGaussianHMM(self.num_states, self.input_dim, self.emission_dim)

    def fit(self, emissions, inputs, true_states=None):
        print(f'--- Begin fitting {self.__class__.__name__} ---')
        key = jr.PRNGKey(self.seed)

        schmm = SharedCovGHMM(self.num_states, self.emission_dim, self.seed)
        schmm.fit(emissions, inputs, true_states)

        init_params, props = self.hmm.initialize(key=key,
                                                 emission_means=schmm.learned_params.emissions.means,
                                                 emission_covariance=schmm.learned_params.emissions.cov,
                                                 )
        self.learned_params, self.learned_lps = self.hmm.fit_em(init_params, props, emissions=emissions, inputs=inputs, num_iters=50)
        self.fit_success = ~np.any(np.isnan(self.learned_params.transitions.weights))
        print(f"\n--- {self.__class__.__name__} Training Finished --- (SUCCESS={self.fit_success})")
        return
