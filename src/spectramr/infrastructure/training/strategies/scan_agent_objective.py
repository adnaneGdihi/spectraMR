"""Learn which scan a simulated patient gets next (``training.multi_parameter.scan_agent``).

The generator is the mapping network, frozen unless ``joint``. A training step plays an episode a
patient and updates the policy; validation runs it and the baselines at one time budget. Reward
and scores read the simulation's true maps, the policy does not. Training data is SIMULATED.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.parallel_groups import dp_rank
from spectramr.core.seeding import SeedPlan, generator_from_seed
from spectramr.infrastructure.distributed.collective_forward import (
    has_collective_forward,
    wanted_by_any_rank,
)
from spectramr.infrastructure.training.optimizer_registry import create_optimizer
from spectramr.infrastructure.training.policy_actions import (
    draw_settings,
    sample_discrete,
    settings_log_prob,
)
from spectramr.infrastructure.training.policy_gradient import (
    POLICY_ALGORITHMS,
    actor_critic_loss,
    masked_log_probs,
    normalised,
)
from spectramr.infrastructure.training.scan_design import Plan
from spectramr.infrastructure.training.scan_environment import Patient, ScanEnvironment
from spectramr.infrastructure.training.scan_history_extra import extra_width
from spectramr.infrastructure.training.scan_menu import agent_seed
from spectramr.infrastructure.training.scan_policy_net import AgentNets
from spectramr.infrastructure.training.scan_settings_environment import SettingsEnvironment

from .scan_agent_baselines import MAP_READERS, Turn
from .scan_agent_replay import MapperReplay, mapper_configs
from .scan_agent_rollout import (
    REWARD_SCALES,
    Rollout,
    baseline_action,
    play_blind,
    require_finished,
    write_provenance,
)
from .scan_agent_state import batch_patients, mapped, planes_of, refuse_config, state_width
from .scan_agent_terms import EpisodeTerms

__all__ = ["REWARD_SCALES", "SCAN_ACTIONS", "ScanAgentObjective"]

SCAN_ACTIONS: dict[str, type[ScanEnvironment]] = {
    "menu": ScanEnvironment,
    "settings": SettingsEnvironment,
}

logger = logging.getLogger(__name__)


class ScanAgentObjective:
    #: Every rank must call the mapping network equally often (FSDP, ZeRO-3).
    collective = False

    def __init__(self, strategy: Any, cfg: Any) -> None:
        agent = cfg.scan_agent
        self.strategy, self.cfg, self.agent = strategy, cfg, agent
        data = strategy.config.data.scanner_twin
        self.mapper = strategy.env.generator
        network = unwrap_model(self.mapper)
        refuse_config(
            strategy.config, cfg, network, data, getattr(strategy, "adapter_chains", None)
        )
        self.weights = strategy.env.generator_weights
        if self.weights is None:
            raise ValueError("scan_agent.mapper was not loaded into the generator before its wrap")
        network.requires_grad_(agent.joint).eval()
        self.collective = has_collective_forward(strategy.config)
        self.plan = SeedPlan.from_settings(strategy.config)
        self.env = SCAN_ACTIONS[agent.actions](data, agent, self.plan, strategy.device)
        block = getattr(cfg, "universal", None)
        if agent.joint and block is not None and (block.synthesis or block.sharpening):
            self.env.keep_references()
        reads_faults = "faults" in getattr(getattr(network, "errors", None), "names", ())
        if agent.faults is not None or (agent.joint and reads_faults):
            self.env.note_faults()
        nets = AgentNets(
            agent.network.name, state_width(self.env, agent), self.env.actions,
            agent.network.image_size, agent.network.hidden_dim,
            (len(self.env.choices), self.env.params) if self.env.params else None,
            history=agent.state == "settings", further=extra_width(self.env, agent),
        ).to(strategy.device)  # fmt: skip
        strategy._agent_nets = strategy.register_owned_module(
            "_agent_nets", nets, own_optimizer=True
        )
        opt = agent.algorithm.optimizer
        strategy._agent_optimizer = create_optimizer(
            opt.type, nets.parameters(), lr=opt.learning_rate, weight_decay=opt.weight_decay
        )
        self.single: int | None = None
        self.plans: dict[str, dict[str, Plan]] = {}
        self.replay = MapperReplay(agent.mapper_replay)
        self._stamped = False

    def patients_of(self, batch: Any) -> tuple[list[Patient], list[str | None]]:
        return batch_patients(self.env.menu, self.agent, batch)

    @torch.no_grad()
    def rollout(
        self,
        patients: list[Patient],
        presets: list[str | None],
        generator: torch.Generator,
        choose: Callable[[Turn], torch.Tensor] | None = None,
        *,
        sample: bool = False,
        single: int = -1,
        plans: Mapping[str, Plan] | None = None,
        on_scan: Callable[..., None] | None = None,
    ) -> Rollout:
        """One episode a patient under ``choose``, or the policy (``sample``, else its mode)."""
        env, nets = self.env, self.strategy._agent_nets
        training = self.mapper.training
        self.mapper.eval()
        episode = env.reset(patients, presets)
        terms = EpisodeTerms(self, episode)
        carried = terms.carried
        blind = carried is None and on_scan is None  # nobody reads the maps on the way
        if blind and choose is not None and choose not in MAP_READERS:

            def turn() -> Turn:
                return Turn(env, episode, {}, {}, env.valid(episode), generator,
                            self.cfg.likelihood, single, plans, {})  # fmt: skip

            play_blind(env, episode, choose, turn, terms.look)
            observation = env.observe(episode)
            maps = mapped(self, observation)
            ended = terms.close(maps, observation, terms.level(maps, observation))
            self.mapper.train(training)
            none = ended[0].new_zeros(0)  # a baseline's steps are never trained on
            return Rollout(*[none] * 10, episode, observation, maps, maps, *ended)
        observation = env.observe(episode)
        maps = terms.first = mapped(self, observation)
        level = terms.level(maps, observation)
        if on_scan is not None:
            on_scan(episode, maps, level.graded.error)
        steps: list[tuple] = []
        for _ in range(terms.rounds):
            # A finished patient plays on without effect until every rank's have finished.
            if not self.goes_on(episode):
                break
            valid = env.valid(episode)
            alive = level.value.new_tensor([not d for d in episode.done])
            planes, used, history = planes_of(self, maps, episode, observation, carried)
            logits, value, *moments = nets(planes, used, history)
            log_p, _ = masked_log_probs(logits, valid[:, : env.actions])
            u = level.value.new_zeros((len(patients), env.params))
            fractions = None
            if choose is not None:
                turn = Turn(env, episode, observation, maps, valid, generator,
                            self.cfg.likelihood, single, plans, {})  # fmt: skip
                action, fractions = baseline_action(choose, turn)
            else:
                action = sample_discrete(log_p, generator) if sample else log_p.argmax(1)
                if env.params:
                    u = draw_settings(
                        moments[0], action, self.agent.settings.init_std, generator, sample=sample
                    )
                    fractions = u.sigmoid()
            # A scanner chosen now has no score yet: its step is rewarded the level it starts at
            fresh = level.value.new_tensor([not c for c in episode.chosen])
            draws = None if fractions is None else fractions.tolist()
            minutes = level.value.new_tensor(env.step(episode, action.tolist(), draws))
            taken = log_p.gather(1, action.clamp_max(env.actions - 1)[:, None])[:, 0]
            if env.params and choose is None:
                extra, _ = settings_log_prob(
                    moments[0], action, u, env.used_params, log_p.exp(),
                    self.agent.settings.init_std,
                )  # fmt: skip
                taken = taken + extra
            before, had, previous = maps, observation, level.value
            observation = env.observe(episode)
            maps = mapped(self, observation)
            level = terms.level(maps, observation)
            fall = torch.where(fresh > 0, -level.value, previous - level.value)
            fall = fall + (1 - fresh) * terms.gain(before, had, maps, observation)
            reward = REWARD_SCALES[self.agent.reward.scale](fall, minutes) * alive
            if on_scan is not None:
                on_scan(episode, maps, level.graded.error)
            if (back := terms.next_visit(maps, observation, level)) is not None:
                owed, turned, observation, maps, level = back
                reward = reward - owed
                if on_scan is not None and any(turned):
                    on_scan(episode, maps, level.graded.error, turned)
            step = (planes, used, history, valid, action, u, taken, value, reward, alive)
            steps.append(step)
        require_finished(episode)
        self.mapper.train(training)
        stacked = [torch.stack(column) for column in zip(*steps, strict=True)]
        ended = terms.close(maps, observation, level)
        return Rollout(*stacked, episode, observation, terms.first, maps, *ended)

    def goes_on(self, episode: Any) -> bool:
        return self.on_any_rank(not all(episode.done))

    def on_any_rank(self, wanted: bool) -> bool:
        """``wanted`` here, or on another rank whose calls of the wrapped network this one must join."""
        return wanted_by_any_rank(wanted, self.env.device) if self.collective else wanted

    def step_configs(self, batch: Any) -> list[dict[str, Any]]:
        """The updates of one rollout: the policy's, then the mapping network's when ``joint``."""
        strategy, cfg = self.strategy, self.agent.algorithm
        nets = strategy._agent_nets
        self.stamp()
        patients, presets = self.patients_of(batch)
        nets.rollouts += 1
        # Other patients on each rank: other draws too.
        generator = generator_from_seed(
            agent_seed(self.plan, "action", "train", int(nets.rollouts), rank=dp_rank())
        )
        roll = self.rollout(patients, presets, generator, sample=True)
        algorithm = POLICY_ALGORITHMS[cfg.name]
        advantage, target = algorithm.targets(roll.rewards, roll.values, roll.alive, cfg)
        if cfg.normalise_advantage:
            advantage = normalised(advantage, roll.alive)
        planes, used, history, valid, actions, draws, old, alive = (
            x.flatten(0, 1)
            for x in (
                roll.planes, roll.used, roll.history, roll.valid[..., : self.env.actions],
                roll.actions, roll.draws, roll.log_p, roll.alive,
            )
        )  # fmt: skip
        advantage, target = advantage.flatten(), target.flatten()
        returned = (roll.rewards.sum() / max(1, len(patients))).detach()
        final = roll.error.mean()
        seconds = roll.found["seconds"].mean()

        def policy_closure() -> torch.Tensor:
            logits, value, *moments = strategy.call_owned("_agent_nets", planes, used, history)
            log_p, entropy = masked_log_probs(logits, valid)
            taken = log_p.gather(1, actions[:, None])[:, 0]
            if self.env.params:
                extra, more = settings_log_prob(
                    moments[0], actions, draws, self.env.used_params, log_p.exp(),
                    self.agent.settings.init_std,
                )  # fmt: skip
                taken, entropy = taken + extra, entropy + more
            surrogate = algorithm.surrogate(taken, old, advantage, cfg) + cfg.entropy * entropy
            loss = actor_critic_loss(surrogate, value, target, alive, cfg.value_coef)
            strategy._last_step_metrics = {
                "g_total_loss": loss.detach(),
                "agent_return": returned,
                "agent_error": final,
                "agent_seconds": seconds,
            }
            return loss

        configs = [
            {
                "optimizer": strategy._agent_optimizer,
                "closure": policy_closure,
                "model": nets,
                "name": "policy",
                "own_optimizer": True,
            }
            for _ in range(algorithm.epochs(cfg))
        ]
        if self.agent.joint:
            configs += mapper_configs(self, roll, generator)
        del roll  # the closures outlive this call
        return configs

    def reset(self) -> None:
        """A validation pass begins: a jointly trained mapper moves what was chosen on it."""
        if self.agent.joint:
            self.single = None
            self.plans.pop("best_plan", None)

    def stamp(self) -> None:
        """What the policy was given: the mapper's file and each row's time and relative SAR."""
        if self._stamped:
            return
        self._stamped = True
        record = {
            "simulated": True,
            "mapper": self.weights.stamp(),
            **self.env.describe(),
            "scan_agent": self.agent.model_dump(mode="json"),
        }
        write_provenance(self.strategy.config.training.output_dir, record)
        logger.info("[scan_agent] SIMULATED patients; scan seconds %s", record["seconds"])
