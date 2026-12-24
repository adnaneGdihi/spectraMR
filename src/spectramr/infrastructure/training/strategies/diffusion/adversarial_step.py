"""Adversarial (discriminator) train step of DiffusionTrainingStrategy."""

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.mixins.adversarial import (
    _resolve_disc_updates,
    assemble_adversarial_step_configs,
    record_critic_diagnostics,
    run_keeping_critic_metrics,
    set_critic_trainable,
)
from spectramr.models.losses.critic_domain_config import critic_input_domain, loss_output_domain


def adversarial_step_configs(
    self, discriminator, batch, epoch, input_batch, target_batch, kwargs, *, base_step
):
    config = self.env.config if self.env else self.config
    iteration = resolve_loop_iteration(self)
    num_d_updates = _resolve_disc_updates(config, iteration=iteration)
    critic_takes_complex = self._critic_accepts_complex(config)
    # Both halves of the #1920 seam, resolved once per step rather than per
    # closure: the generator's declared output domain and the critic's
    # declared input domain. Either being None means no conversion.
    generator_domain = loss_output_domain(config)
    critic_domain = critic_input_domain(config)
    self._wire_critic_smaps(discriminator)

    if input_batch is None or target_batch is None:
        input_batch, target_batch = self._unpack_batch(batch)

    self._last_step_metrics = {}

    def make_d_closure():
        def d_closure() -> torch.Tensor:
            # The critic trains on its own step, so its parameters need grad
            # here; the generator step re-freezes them.
            set_critic_trainable(discriminator, True)
            with torch.no_grad():
                fake, critic_cond, prepared_target = self._fake_for_critic(
                    input_batch, target_batch, epoch, iteration, kwargs.get("batch_data")
                )
            fake, real = self._align_for_critic(
                fake,
                # The target THIS fake was prepared against, not the raw
                # one this closure closed over: the preparation may have
                # normalized, flattened or re-aligned it, and scoring
                # across that gap is separable on scale alone.
                prepared_target,
                critic_takes_complex,
                generator_domain=generator_domain,
                critic_domain=critic_domain,
            )
            d_out = self._adversarial_loss_computer().compute_discriminator_loss(
                real=real,
                fake=fake,
                discriminator=discriminator,
                epoch=epoch,
                iteration=iteration,
                # The t/contrast the fake was actually drawn at, carried out
                # of ``_fake_for_critic`` rather than re-derived (#1931).
                # ``discriminator`` here is the BARE module -- the D step
                # converts tensors, not the callable -- which is what keeps
                # R1's ``isinstance(discriminator, nn.Module)`` guard from
                # silently zeroing the penalty. See ``DomainAdaptedCritic``.
                critic_cond=critic_cond,
            )
            d_total = d_out.total if hasattr(d_out, "total") else d_out
            record_critic_diagnostics(self._critic_window, d_out, discriminator)
            with torch.no_grad():
                self._last_step_metrics["d_total_loss"] = d_total.detach()
                for k, v in getattr(d_out, "components", {}).items():
                    if torch.is_tensor(v):
                        self._last_step_metrics[f"d_{k}"] = v.detach()
            return d_total

        return d_closure

    base_configs = base_step()
    g_config = base_configs[-1]

    def g_closure() -> torch.Tensor:
        """The base generator closure, with the critic frozen for its duration.

        ``GANTrainingStrategy._train_generator_step`` does this and the
        diffusion path did not. It is not merely a saved backward: with the
        generator-side adversarial term now actually computed,
        ``discriminator(pred)`` runs inside the G step, so D's parameters
        accumulate gradient from the GENERATOR's objective. Under gradient
        accumulation those survive to D's own ``optimizer.step()`` -- the
        "G trains D" leak. ``opt_d.zero_grad`` at the next D step hides it
        whenever accumulation is off, which is what makes it the kind of bug
        that shows up only in the configuration nobody smoke-tests.

        Freezing the PARAMETERS does not cut the graph: the adversarial term
        still reaches ``pred`` through D, which is the whole point. The D
        step re-enables grad at its entry.
        """
        set_critic_trainable(discriminator, False)
        return run_keeping_critic_metrics(self, g_config["closure"])

    return assemble_adversarial_step_configs(
        num_d_updates=num_d_updates,
        d_closure_factory=make_d_closure,
        g_closure=g_closure,
        discriminator=discriminator,
        generator=self.env.generator,
        opt_d=self.env.opt_d,
        opt_g=g_config["optimizer"],
    )
