from dynamax.hidden_markov_model.models.input_driven_shared_cov_gaussian_hmm import InputDrivenSharedCovarianceGaussianHMM
from hmmmodels.idGHMM import IDGHMM


class IDSharedCovGHMM(IDGHMM):
    """IDGHMM whose states share one emission covariance.

    Starts at random, as SharedCovGHMM does.
    """
    prefix = 'idscgHMM'

    def __init__(self, num_states, input_dim, emission_dim, seed=0, task_config=None):
        super().__init__(num_states, input_dim, emission_dim, seed, task_config)
        self.hmm = InputDrivenSharedCovarianceGaussianHMM(self.num_states, self.input_dim, self.emission_dim)
