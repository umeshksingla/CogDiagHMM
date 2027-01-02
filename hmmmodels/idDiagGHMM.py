from dynamax.hidden_markov_model.models.input_driven_diagonal_gaussian_hmm import InputDrivenDiagonalGaussianHMM
from hmmmodels.idGHMM import IDGHMM


class IDDiagGHMM(IDGHMM):
    """IDGHMM with a diagonal emission covariance for each state.

    Starts from k-means, as DiagGHMM does.
    """
    prefix = 'iddgHMM'

    def __init__(self, num_states, input_dim, emission_dim, seed=0, task_config=None):
        super().__init__(num_states, input_dim, emission_dim, seed, task_config)
        self.hmm = InputDrivenDiagonalGaussianHMM(self.num_states, self.input_dim, self.emission_dim)

    def _initialize(self, key, emissions):
        # As in DiagGHMM: dynamax's default ("prior") start for diagonal Gaussians draws state means far outside
        # the data, so EM collapses onto one state. Start from k-means instead.
        return self.hmm.initialize(key=key, method='kmeans', emissions=emissions)
