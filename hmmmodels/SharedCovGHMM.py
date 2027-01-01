from hmmmodels.GHMM import GHMM

from dynamax.hidden_markov_model import SharedCovarianceGaussianHMM


class SharedCovGHMM(GHMM):
    """Gaussian HMM whose states share one emission covariance."""
    prefix = 'scgHMM'

    def __init__(self, num_states, emission_dim, seed=10, task_config=None):
        super().__init__(num_states, emission_dim, seed, task_config)
        self.hmm = SharedCovarianceGaussianHMM(self.num_states, self.emission_dim)
