import tensorflow_probability.substrates.jax.distributions as tfd
import numpy as np
import jax.numpy as jnp
from hmmmodels.BaseModel import BaseModel


class Chance(BaseModel):

    prefix = 'chance'

    def __init__(self, emission_dim, task_config=None):
        """
        """
        self.seed = None
        self.input_dim = None
        self.num_states = None
        self.emission_dim = emission_dim
        self.task_config = task_config
        self.learned_params = None
        self.learned_lps = None
        super().__init__()

    @property
    def model(self):
        """The fitted Gaussian, built from learned_params, so it also exists on a model loaded from a checkpoint."""
        return tfd.MultivariateNormalFullCovariance(loc=self.learned_params['mu'],
                                                    covariance_matrix=jnp.atleast_2d(self.learned_params['cov']))

    def fit(self, emissions, inputs, true_states=None):
        y = np.concatenate(emissions, axis=0)
        mu = jnp.mean(y, axis=0)
        cov = jnp.cov(y.T)
        self.learned_params = {'mu': mu, 'cov': cov}
        self.learned_lps = []  # no EM, so no log-probability trace; get_data_logprob gives the chance log likelihood
        self.fit_success = (~np.any(np.isnan([self.learned_params['mu']]))) | (~np.any(np.isnan([self.learned_params['cov']])))
        print("\n--- Chance Model Fitting Finished ---")
        return

    def predict_soft(self, emissions, inputs):
        """
        :param emissions: Unused
        :param inputs:
        :return:
        """
        X_tr = inputs.reshape(-1, inputs.shape[-1])
        y_preds = np.tile(self.learned_params['mu'], (X_tr.shape[0], 1))
        y_preds = y_preds.reshape(inputs.shape[0], -1, self.emission_dim)
        return y_preds

    def get_data_logprob(self, emissions, inputs):
        """Log probability of the data under the fitted chance model (fit's mean and covariance), so that
        training and held-out data are scored by the same chance model."""
        chance_lp = self.model.log_prob(np.concatenate(emissions, axis=0)).sum()
        print("chance lp", chance_lp)
        return chance_lp
