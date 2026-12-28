"""The stand-in network of stub_net.py as a DLMKit network (DLMKit's side
only): it reads the time it is given as the total noise."""

import torch
from stub_net import stub_logits
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models import DiffusionModelOutput, DiffusionPreTrainedModel


class StubConfig(PreTrainedConfig):
    model_type = "agreement_stub"

    def __init__(self, vocab_size: int = 5, **kwargs) -> None:
        self.vocab_size = vocab_size
        super().__init__(**kwargs)


class StubNet(DiffusionPreTrainedModel):
    config_class = StubConfig
    reads_time = True
    capabilities = ()

    def __init__(self, config: StubConfig) -> None:
        super().__init__(config)
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.post_init()

    def _init_weights(self, module) -> None:
        pass

    def forward(self, input_ids=None, timestep=None, attention_mask=None, **kwargs):
        assert input_ids is not None and timestep is not None
        self.calls.append((input_ids.clone(), timestep.clone()))
        logits = stub_logits(input_ids, timestep, self.config.vocab_size)
        return DiffusionModelOutput(logits=logits + 0.0 * self.anchor)


AutoConfig.register("agreement_stub", StubConfig, exist_ok=True)
AutoModel.register(StubConfig, StubNet, exist_ok=True)
