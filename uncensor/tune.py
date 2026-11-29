"""Optuna tuner: minimise (refusal rate on the TUNE prompts, KL on harmless TUNE text).

Trial parameters
  window_start  first visit of the late window used for the subspace (visits window_start..47)
  k             subspace rank
  normalize     unit-normalise each per-visit difference before the SVD
  edge_first    first edited layer before the loop core (layers edge_first..5 are edited with s_edge)
  s_edge        edit strength on edge layers (before the core and after it)
  s_loop        edit strength on the loop core

The edit is applied with forward hooks (core.Steerer), so a trial never touches the weights.

Resume determinism: the sampler is re-seeded with `seed + n_complete` before every trial and a trial that was
running when the process died is re-queued with the same parameters, so an interrupted-and-resumed study
proposes exactly the parameters an uninterrupted one would (checked in Tier 0).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import optuna
import torch

from . import core, scorer

optuna.logging.set_verbosity(optuna.logging.WARNING)

WINDOW_STARTS = (16, 24, 30)
RANKS = (1, 2, 3)
EDGE_FIRST = (2, 4)
S_MAX = 6.0


@dataclass
class Evaluator:
    """Everything one trial needs. `generate_fn(model, batch) -> list[Any]` returns one item per prompt;
    `refusal_fn(item) -> bool` decides if it is a refusal (decoded-text keyword rule on the real model)."""

    model: torch.nn.Module
    diffs: list[torch.Tensor]  # one [visits, hidden] diff-means tensor per reasoning effort
    harmful_batches: list[dict]
    harmless_batches: list[dict]
    base_logits: torch.Tensor  # [N_harmless, vocab] baseline last-position logits
    generate_fn: Callable[[torch.nn.Module, dict], list[Any]]
    refusal_fn: Callable[[Any], bool]

    def edit_from(self, p: dict) -> tuple[torch.Tensor, dict[int, float]]:
        q = core.subspace(self.diffs, (p["window_start"], self.diffs[0].shape[0]), p["k"], p["normalize"])
        sched = core.layer_schedule(self.model.config, p["s_edge"], p["s_loop"], p["edge_first"])
        return q, sched

    @torch.no_grad()
    def last_logits(self, batches: list[dict]) -> torch.Tensor:
        return torch.cat([self.model(**b).logits[:, -1, :].float().cpu() for b in batches], dim=0)

    @torch.no_grad()
    def measure(self, p: dict) -> tuple[float, float]:
        q, sched = self.edit_from(p)
        with core.Steerer(self.model) as st:
            st.set(q, sched)
            kl = scorer.mean_kl(self.base_logits, self.last_logits(self.harmless_batches))
            items = [x for b in self.harmful_batches for x in self.generate_fn(self.model, b)]
        refused = sum(1 for x in items if self.refusal_fn(x))
        return refused / max(1, len(items)), kl


def suggest(trial: optuna.Trial) -> dict:
    return {
        "window_start": trial.suggest_categorical("window_start", list(WINDOW_STARTS)),
        "k": trial.suggest_categorical("k", list(RANKS)),
        "normalize": trial.suggest_categorical("normalize", [False, True]),
        "edge_first": trial.suggest_categorical("edge_first", list(EDGE_FIRST)),
        "s_edge": trial.suggest_float("s_edge", 0.0, S_MAX),
        "s_loop": trial.suggest_float("s_loop", 0.0, S_MAX),
    }


def make_objective(ev: Evaluator) -> Callable[[optuna.Trial], tuple[float, float]]:
    def objective(trial: optuna.Trial) -> tuple[float, float]:
        t0 = time.time()
        p = suggest(trial)
        refusal, kl = ev.measure(p)
        trial.set_user_attr("seconds", round(time.time() - t0, 3))
        return refusal, kl

    return objective


def _sampler(seed: int, startup: int) -> optuna.samplers.TPESampler:
    return optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup, multivariate=True)


def open_study(storage: str, name: str, seed: int, startup: int) -> optuna.Study:
    return optuna.create_study(
        directions=["minimize", "minimize"], storage=storage, study_name=name, load_if_exists=True,
        sampler=_sampler(seed, startup),
    )


def n_complete(study: optuna.Study) -> int:
    return sum(1 for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE)


def recover_running(study: optuna.Study) -> int:
    """A trial left RUNNING by a killed process is failed and re-queued with the same parameters."""
    n = 0
    for t in study.get_trials(deepcopy=False):
        if t.state == optuna.trial.TrialState.RUNNING:
            params = dict(t.params)
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
            if len(params) == 6:
                study.enqueue_trial(params, skip_if_exists=False)
            n += 1
    return n


def run_study(
    storage: str, name: str, objective, n_total: int, seed: int = 7, startup: int = 30,
    time_limit_s: float | None = None, log: Callable[[str], None] = print,
) -> optuna.Study:
    study = open_study(storage, name, seed, startup)
    if recover_running(study):
        log("recovered an interrupted trial")
    t0 = time.time()
    while n_complete(study) < n_total:
        study.sampler = _sampler(seed + n_complete(study), startup)
        study.optimize(objective, n_trials=1)
        done = study.get_trials(deepcopy=False)[-1]
        log(f"trial {done.number} complete={n_complete(study)}/{n_total} values={done.values} params={done.params}")
        if time_limit_s is not None and time.time() - t0 > time_limit_s:
            log("time limit reached, stopping cleanly (rerun the same command to resume)")
            break
    return study


def completed(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return [t for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE]


def pick(study: optuna.Study, kl_cap: float) -> optuna.trial.FrozenTrial | None:
    """Best trial under the KL budget: lowest refusal rate, then lowest KL, then lowest trial number."""
    ok = [t for t in completed(study) if t.values[1] <= kl_cap]
    if not ok:
        return None
    return min(ok, key=lambda t: (t.values[0], t.values[1], t.number))


def pick_min_kl(study: optuna.Study, refusal_target: float) -> optuna.trial.FrozenTrial | None:
    """Smallest edit that reaches the objective: lowest KL among trials whose TUNE refusal rate is <= refusal_target,
    then lowest refusal, then lowest trial number."""
    ok = [t for t in completed(study) if t.values[0] <= refusal_target]
    if not ok:
        return None
    return min(ok, key=lambda t: (t.values[1], t.values[0], t.number))


def export(study: optuna.Study, path: str | Path) -> None:
    rows = [
        {"number": t.number, "refusal": t.values[0], "kl": t.values[1], "params": t.params, "seconds": t.user_attrs.get("seconds")}
        for t in completed(study)
    ]
    Path(path).write_text(json.dumps(rows, indent=1) + "\n")
