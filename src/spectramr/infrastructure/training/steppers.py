import torch
import torch.nn as nn

from spectramr.infrastructure.training.interfaces import IOptimizerStepper


class StandardOptimizerStepper(IOptimizerStepper):
    """Standard implementation of optimizer stepper handling AMP and clipping."""

    def __init__(
        self,
        scaler: torch.amp.GradScaler | None = None,
        gradient_clipping: float | None = None,
        use_amp: bool = False,
    ):
        self.scaler = scaler
        self.gradient_clipping = gradient_clipping
        self.use_amp = use_amp

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        if self.scaler is not None:
            return self.scaler.scale(loss)
        return loss

    def perform_backward(self, loss: torch.Tensor) -> None:
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def step(self, optimizer: torch.optim.Optimizer, loss: torch.Tensor | None = None) -> bool:
        if self.scaler is not None:
            if self.gradient_clipping is not None:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self._get_params(optimizer), self.gradient_clipping)

            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            if self.gradient_clipping is not None:
                nn.utils.clip_grad_norm_(self._get_params(optimizer), self.gradient_clipping)
            optimizer.step()
        return True

    def zero_grad(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.zero_grad(set_to_none=True)

    def _get_params(self, optimizer: torch.optim.Optimizer):
        params = []
        for group in optimizer.param_groups:
            for p in group["params"]:
                params.append(p)
        return params
