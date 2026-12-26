"""The publisher-named Nemotron-Labs-Sigma model in the form that the port's
own tests (``tests/models/ports/test_nemotron_sigma.py``) drive."""

from types import SimpleNamespace
from typing import Any, cast

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit.models import DiffusionLanguageModel
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from dlmkit.objectives import InferenceOnlyObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.schedules import CosineGaussianSchedule


def bound(model: NemotronLabsSigmaModel) -> BoundMethod:
    """The model with the components of ``nemotron_sigma_config``."""
    method = DiffusionMethod(
        GaussianDiffusion(CosineGaussianSchedule()),
        SoftmaxParameterization(),
        InferenceOnlyObjective(),
    )
    return method.bind(model.eval())


def as_composed(model: NemotronLabsSigmaModel) -> DiffusionLanguageModel:
    """What the port's tests read of a composed model: ``predict``, and a
    ``network`` whose backbone and output layer have the names ``model`` and
    ``lm_head``. The names are given here, outside the model."""
    network = SimpleNamespace(
        model=model.encoder,
        lm_head=model.diffusion_head,
        normalized_embedding_matrix=model.normalized_embedding_matrix,
        gamma_endpoints=model.gamma_endpoints,
        register_forward_hook=model.register_forward_hook,
    )
    view: Any = SimpleNamespace(network=network, predict=bound(model).predict)
    return cast(DiffusionLanguageModel, view)
