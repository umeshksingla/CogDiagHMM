from typing import NamedTuple, Optional, Tuple, Union

import numpy as np
import jax.random as jr
import optax
from jaxtyping import Array, Float

from dynamax.hidden_markov_model.models.abstractions import HMM, HMMParameterSet, HMMPropertySet
from dynamax.hidden_markov_model.models.gaussian_hmm import (
    SharedCovarianceGaussianHMMEmissions, ParamsSharedCovarianceGaussianHMMEmissions)
from dynamax.hidden_markov_model.models.inputdriven_linreg_hmm import (
    InputDrivenHMMTransitions, InputDrivenHMMInitialState,
    ParamsInputDrivenHMMTransitions, ParamsInputDrivenHMMInitialState)
from dynamax.types import Scalar

from hmmmodels.idGHMM import IDGHMM
from hmmmodels.SharedCovGHMM import SharedCovGHMM


class ParamsInputDrivenSharedCovarianceGaussianHMM(NamedTuple):
    """Parameters for an input-driven Gaussian HMM with a shared emission covariance."""
    initial: ParamsInputDrivenHMMInitialState
    transitions: ParamsInputDrivenHMMTransitions
    emissions: ParamsSharedCovarianceGaussianHMMEmissions


class InputDrivenSharedCovarianceGaussianHMM(HMM):
    """InputDrivenGaussianHMM, but all states share one emission covariance."""

    def __init__(self,
                 num_states: int,
                 input_dim: int,
                 emission_dim: int,
                 m_step_optimizer: optax.GradientTransformation = optax.adam(1e-2),
                 m_step_num_iters: int = 50,
                 emission_prior_mean: Union[Scalar, Float[Array, " emission_dim"]] = 0.0,
                 emission_prior_concentration: Scalar = 1e-4,
                 emission_prior_scale: Union[Scalar, Float[Array, "emission_dim emission_dim"]] = 1e-4,
                 emission_prior_extra_df: Scalar = 0.1
                 ):
        self.emission_dim = emission_dim
        self.input_dim = input_dim
        initial_component = InputDrivenHMMInitialState(num_states, input_dim,
                                                       m_step_optimizer=m_step_optimizer,
                                                       m_step_num_iters=m_step_num_iters)
        transition_component = InputDrivenHMMTransitions(num_states, input_dim,
                                                         m_step_optimizer=m_step_optimizer,
                                                         m_step_num_iters=m_step_num_iters)
        emission_component = SharedCovarianceGaussianHMMEmissions(num_states, emission_dim,
                                                                  emission_prior_mean=emission_prior_mean,
                                                                  emission_prior_concentration=emission_prior_concentration,
                                                                  emission_prior_scale=emission_prior_scale,
                                                                  emission_prior_extra_df=emission_prior_extra_df)
        super().__init__(num_states, initial_component, transition_component, emission_component)

    @property
    def inputs_shape(self):
        return (self.input_dim,)

    def initialize(self,
                   key: Array = jr.PRNGKey(0),
                   method: str = "prior",
                   initial_probs: Optional[Float[Array, " num_states"]] = None,
                   emission_means: Optional[Float[Array, "num_states emission_dim"]] = None,
                   emission_covariance: Optional[Float[Array, "emission_dim emission_dim"]] = None,
                   emissions: Optional[Float[Array, "num_timesteps emission_dim"]] = None
                   ) -> Tuple[HMMParameterSet, HMMPropertySet]:
        key1, key2, key3 = jr.split(key, 3)
        params, props = dict(), dict()
        params["initial"], props["initial"] = self.initial_component.initialize(key1, method=method, initial_probs=initial_probs)
        params["transitions"], props["transitions"] = self.transition_component.initialize(key2, method=method)
        params["emissions"], props["emissions"] = self.emission_component.initialize(key3, method=method,
                                                                                     emission_means=emission_means,
                                                                                     emission_covariance=emission_covariance,
                                                                                     emissions=emissions)
        return ParamsInputDrivenSharedCovarianceGaussianHMM(**params), ParamsInputDrivenSharedCovarianceGaussianHMM(**props)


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
