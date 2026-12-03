"""V-CECE: Visual Counterfactual Explanations via Conceptual Edits (NeurIPS 2025).

Near-faithful implementation of Spanos et al., NeurIPS 2025 (arXiv:2509.16567, NickSpanos55/v-cece)
and CECE semantic matching (Filandrianos et al., IJCAI 2023, geofila/Semantic-Counterfactuals),
with a strict reproduction mode (``v_cece_repro``) and two explicitly separated research variants:

1. ``v_cece`` / ``v_cece_repro`` (NeurIPS 2025 method & strict reproduction mode):
   - Uses annotated source concepts and retrieves the semantically closest target-class reference
     image from an annotated reference dataset by minimizing WordNet semantic edit distance.
   - ``v_cece_repro`` additionally enforces a pinned ``vlm_model``, forbids prompt fallbacks when
     a VLM query fails, and locks the diffusion hyperparameters to the paper's exact settings.
   - Computes substitution, deletion, and insertion costs using shortest-path distances on the
     WordNet noun hierarchy (or official CECE MSQ hypernym-path symmetric difference when
     ``distance_metric="cece_msq"``):
       c_sub(s, t) = d_G(s, t)
       c_del(s)    = d_G(s, top)
       c_ins(t)    = d_G(top, t)
   - Jointly optimizes substitutions, deletions, and insertions via an augmented (m + n) x (m + n)
     Hungarian bipartite assignment matrix with deletion and insertion dummy nodes.
   - Sequences edits via Local (iterative per-step VLM selection on the updated image with JSON
     schema validation and retry), Global (empirical concept-edit importance across dataset
     transitions, Eq. 2 / ``cece.xDataset.global_explanation``), or Local-Global (image-specific
     edits ranked by empirical global importance, with context-aware VLM prompts for object
     insertion region and removal background).
   - Executes edits through a real generative diffusion inpainting pipeline (AUTOMATIC1111
     WebUI Replacer with GroundingDINO + HQ-SAM + SD v1.5 Inpainting / DPM++ 2M SDE 40 steps, or
     Local Diffusers GroundingDINO + SAM + StableDiffusionInpaintPipeline with DPM++ 2M SDE).

2. ``v_cece_vlm`` (Reference-free VLM concept extraction variant):
   - Replaces dataset concept annotations with VLM-extracted source/target concepts while keeping
     the WordNet shortest-path distance, augmented (m + n) x (m + n) Hungarian matching,
     ordering strategies, and diffusion inpainting pipeline.

3. ``v_cece_attribution`` (Attribution-guided semantic editing variant):
   - Uses GEFA proxy-gradient attribution masks to localize edit regions for the diffusion
     inpainting pipeline.

No heuristic pixel-perturbation fallback is ever used.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import math
import re
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

_WORDNET_LOCK = threading.Lock()
_INF_SENTINEL = 1e9

SUPPORTED_VARIANTS = ("v_cece", "v_cece_repro", "v_cece_vlm", "v_cece_attribution")
SUPPORTED_ORDERINGS = ("local", "global", "global_local")
SUPPORTED_DISTANCE_METRICS = ("wordnet_shortest_path", "cece_msq")


class VCECEError(RuntimeError):
    """Base error raised when V-CECE prerequisites or execution requirements are not met."""


class VCECEConceptError(VCECEError):
    """Raised when WordNet, concept annotations, or noun-synset resolution fails."""


class VCECEGeneratorError(VCECEError):
    """Raised when the diffusion image editor is unconfigured or fails during editing."""


@dataclass(frozen=True)
class VCECEConfig:
    """Configuration for V-CECE, strict reproduction mode, and research variants."""

    variant: str = "v_cece_vlm"  # "v_cece" | "v_cece_repro" | "v_cece_vlm" | "v_cece_attribution"
    ordering: str = "global_local"  # "local" | "global" | "global_local"
    distance_metric: str = "wordnet_shortest_path"  # "wordnet_shortest_path" | "cece_msq"
    webui_url: str = ""
    diffusion_model: str = ""
    grounding_dino_model: str = "IDEA-Research/grounding-dino-base"
    sam_model: str = "facebook/sam-vit-base"
    reference_dataset_path: str = ""
    vlm_model: str = ""  # Optional pinned VLM model identifier for reproducibility
    vlm_temperature: float = 0.0
    vlm_max_retries: int = 2
    verify_edits_visually: bool = False
    normalize_global_importance: bool = False  # False matches official cece integer counts
    max_steps: int | None = None  # None allows the full optimal edit set
    sd_checkpoint: str = "sd-v1-5-inpainting"
    sampler_name: str = "DPM++ 2M SDE"
    denoising_steps: int = 40
    cfg_scale: float = 10.0
    denoise_strength: float = 1.0
    mask_blur: int = 10
    use_hires_fix: bool = True
    device: str = "cpu"
    local_files_only: bool = False


def _normalize_term(term: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\s.-]", " ", str(term or "")).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def _ensure_wordnet():
    """Ensure the NLTK WordNet corpus is loaded; fail explicitly if unavailable."""
    try:
        import nltk
        from nltk.corpus import wordnet as wn
    except ImportError as exc:
        raise VCECEConceptError("NLTK is required for V-CECE WordNet semantic distance.") from exc

    with _WORDNET_LOCK:
        try:
            wn.ensure_loaded()
            return wn
        except LookupError:
            try:
                nltk.download("wordnet", quiet=True)
                wn.ensure_loaded()
                return wn
            except Exception as exc:
                raise VCECEConceptError(
                    "NLTK WordNet corpus is not installed and could not be downloaded. "
                    "Install it with: python -m nltk.downloader wordnet"
                ) from exc


def resolve_noun_synset(term: str) -> Any:
    """Disambiguate a concept term or synset name to a WordNet noun synset."""
    wn = _ensure_wordnet()
    normalized = _normalize_term(term)
    if not normalized:
        raise VCECEConceptError("Cannot resolve an empty concept term to a WordNet synset.")

    with _WORDNET_LOCK:
        # 1. Explicit synset identifier such as "dog.n.01"
        if re.match(r"^[a-z0-9_-]+\.[nvar]\.\d+$", normalized):
            with contextlib.suppress(Exception):
                syn = wn.synset(normalized)
                if syn.pos() == wn.NOUN:
                    return syn

        tokens = [tok for tok in normalized.replace("-", " ").replace("_", " ").split() if tok]
        candidates: list[str] = [
            normalized.replace(" ", "_"),
            normalized.replace(" ", ""),
        ]
        # Right-to-left suffixes & head nouns (e.g. "red traffic light" -> "traffic_light", "light")
        candidates.extend("_".join(tokens[start:]) for start in range(1, len(tokens)))
        candidates.extend(reversed(tokens))

        seen: set[str] = set()
        for cand in candidates:
            if not cand or cand in seen:
                continue
            seen.add(cand)
            synsets = wn.synsets(cand, pos=wn.NOUN)
            if synsets:
                return synsets[0]

    raise VCECEConceptError(
        f"Concept '{term}' could not be disambiguated to a WordNet noun synset."
    )


def substitution_cost(source_synset: Any, target_synset: Any) -> float:
    """WordNet shortest-path substitution cost c_sub(s, t) = d_G(s, t)."""
    if source_synset == target_synset:
        return 0.0
    with _WORDNET_LOCK:
        distance = source_synset.shortest_path_distance(target_synset, simulate_root=True)
    return float("inf") if distance is None else float(distance)


def insertion_cost(target_synset: Any) -> float:
    """WordNet root-to-concept insertion cost c_ins(t) = d_G(top, t)."""
    with _WORDNET_LOCK:
        return float(target_synset.min_depth())


def deletion_cost(source_synset: Any) -> float:
    """WordNet concept-to-root deletion cost c_del(s) = d_G(s, top)."""
    with _WORDNET_LOCK:
        return float(source_synset.min_depth())


def cece_hypernym_closure(term: str) -> set[str]:
    """Official CECE WordNet representation: maximum-length hypernym path unioned with surface term.

    Matches ``cece.wordnet.connect_term_to_wordnet(obj).union([obj])`` from
    ``geofila/Semantic-Counterfactuals`` and ``NickSpanos55/v-cece``.
    """
    normalized = _normalize_term(term)
    syn = resolve_noun_synset(normalized)
    with _WORDNET_LOCK:
        paths = syn.hypernym_paths()
        max_path = max(paths, key=len) if paths else [syn]
        names = {p.name() for p in max_path}
    names.add(normalized)
    return names


def cece_msq_substitution_cost(source_closure: set[str], target_closure: set[str]) -> float:
    """Official CECE ``default_obj_distance``: |obj1 - lca| + |obj2 - lca|."""
    lca = source_closure & target_closure
    return float(len(source_closure - lca) + len(target_closure - lca))


def concept_distance(source_term: str, target_term: str) -> tuple[float, dict[str, Any]]:
    """Compute WordNet shortest-path distance d_G(s, t) and synset metadata."""
    src_syn = resolve_noun_synset(source_term)
    tgt_syn = resolve_noun_synset(target_term)
    dist = substitution_cost(src_syn, tgt_syn)
    with _WORDNET_LOCK:
        lch = src_syn.lowest_common_hypernyms(tgt_syn, simulate_root=True)
    meta = {
        "source_synset": src_syn.name(),
        "target_synset": tgt_syn.name(),
        "source_depth": deletion_cost(src_syn),
        "target_depth": insertion_cost(tgt_syn),
        "lowest_common_hypernyms": [s.name() for s in lch],
    }
    return dist, meta


def _linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve minimum-weight bipartite assignment via SciPy or exact Kuhn-Munkres fallback."""
    try:
        from scipy.optimize import linear_sum_assignment

        return linear_sum_assignment(cost_matrix)
    except Exception:
        mat = np.asarray(cost_matrix, dtype=np.float64)
        m, n = mat.shape
        transposed = False
        if m > n:
            mat = mat.T
            m, n = mat.shape
            transposed = True

        u = np.zeros(m + 1, dtype=np.float64)
        v = np.zeros(n + 1, dtype=np.float64)
        p = np.zeros(n + 1, dtype=int)
        way = np.zeros(n + 1, dtype=int)

        for i in range(1, m + 1):
            p[0] = i
            j0 = 0
            minv = np.full(n + 1, np.inf, dtype=np.float64)
            used = np.zeros(n + 1, dtype=bool)
            while True:
                used[j0] = True
                i0 = p[j0]
                delta = np.inf
                j1 = 0
                for j in range(1, n + 1):
                    if not used[j]:
                        cur = mat[i0 - 1, j - 1] - u[i0] - v[j]
                        if cur < minv[j]:
                            minv[j] = cur
                            way[j] = j0
                        if minv[j] < delta:
                            delta = minv[j]
                            j1 = j
                for j in range(n + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break

        row_ind = []
        col_ind = []
        for j in range(1, n + 1):
            if p[j] > 0:
                row_ind.append(p[j] - 1)
                col_ind.append(j - 1)
        order = np.argsort(col_ind if transposed else row_ind)
        rows = np.asarray(row_ind, dtype=int)[order]
        cols = np.asarray(col_ind, dtype=int)[order]
        return (cols, rows) if transposed else (rows, cols)


def find_conceptual_edits(
    source_concepts: list[str],
    target_concepts: list[str],
    distance_metric: str = "wordnet_shortest_path",
) -> dict[str, Any]:
    """Jointly optimize substitutions, deletions, and insertions via augmented Hungarian matching.

    Constructs the (m + n) x (m + n) augmented cost matrix C (Section 3.1 of V-CECE):
      - C[i, j]     = c_sub(s_i, t_j) = d_G(s_i, t_j)   for i in [0, m), j in [0, n)
      - C[i, n + i] = c_del(s_i)      = d_G(s_i, top)   for i in [0, m) (deletion dummies)
      - C[m + j, j] = c_ins(t_j)      = d_G(top, t_j)   for j in [0, n) (insertion dummies)
      - C[m:, n:]   = 0                                 (dummy-to-dummy block)

    Supports ``distance_metric="wordnet_shortest_path"`` (Section 3.1 graph shortest path) and
    ``distance_metric="cece_msq"`` (official ``cece.refine`` hypernym-path symmetric difference).
    """
    if distance_metric not in SUPPORTED_DISTANCE_METRICS:
        raise VCECEError(
            f"Unsupported distance_metric '{distance_metric}'. "
            f"Choose from {SUPPORTED_DISTANCE_METRICS}."
        )
    src = list(dict.fromkeys(_normalize_term(c) for c in source_concepts if _normalize_term(c)))
    tgt = list(dict.fromkeys(_normalize_term(c) for c in target_concepts if _normalize_term(c)))

    src_synsets = [resolve_noun_synset(c) for c in src]
    tgt_synsets = [resolve_noun_synset(c) for c in tgt]
    src_closures = [cece_hypernym_closure(c) for c in src] if distance_metric == "cece_msq" else []
    tgt_closures = [cece_hypernym_closure(c) for c in tgt] if distance_metric == "cece_msq" else []
    m, n = len(src), len(tgt)

    if m == 0 and n == 0:
        return {
            "substitutions": [],
            "additions": [],
            "addition_details": [],
            "removals": [],
            "removal_details": [],
            "preserved": [],
            "transf": [],
            "added_objs": [],
            "removed_objs": [],
            "distance_metric": distance_metric,
            "total_cost": 0.0,
        }

    cost_matrix = np.full((m + n, m + n), _INF_SENTINEL, dtype=np.float64)

    # 1. Substitution block (m x n)
    for i in range(m):
        for j in range(n):
            if distance_metric == "cece_msq":
                c_sub = cece_msq_substitution_cost(src_closures[i], tgt_closures[j])
            else:
                c_sub = substitution_cost(src_synsets[i], tgt_synsets[j])
            if math.isfinite(c_sub):
                cost_matrix[i, j] = c_sub

    # 2. Deletion dummy diagonal (m x m top-right block)
    for i in range(m):
        cost_matrix[i, n + i] = (
            float(len(src_closures[i]))
            if distance_metric == "cece_msq"
            else deletion_cost(src_synsets[i])
        )

    # 3. Insertion dummy diagonal (n x n bottom-left block)
    for j in range(n):
        cost_matrix[m + j, j] = (
            float(len(tgt_closures[j]))
            if distance_metric == "cece_msq"
            else insertion_cost(tgt_synsets[j])
        )

    # 4. Dummy-to-dummy block (n x m bottom-right block)
    cost_matrix[m:, n:] = 0.0

    rows, cols = _linear_sum_assignment(cost_matrix)

    substitutions: list[dict[str, Any]] = []
    addition_details: list[dict[str, Any]] = []
    removal_details: list[dict[str, Any]] = []
    preserved: list[str] = []
    total_cost = 0.0

    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        cell_cost = float(cost_matrix[r, c])
        if r < m and c < n:
            if cell_cost <= 1e-9:
                preserved.append(src[r])
            else:
                substitutions.append(
                    {
                        "from": src[r],
                        "to": tgt[c],
                        "cost": round(cell_cost, 4),
                        "source_synset": src_synsets[r].name(),
                        "target_synset": tgt_synsets[c].name(),
                    }
                )
                total_cost += cell_cost
        elif r < m and c >= n:
            removal_details.append(
                {
                    "concept": src[r],
                    "cost": round(cell_cost, 4),
                    "synset": src_synsets[r].name(),
                }
            )
            total_cost += cell_cost
        elif r >= m and c < n:
            addition_details.append(
                {
                    "concept": tgt[c],
                    "cost": round(cell_cost, 4),
                    "synset": tgt_synsets[c].name(),
                }
            )
            total_cost += cell_cost
        # r >= m and c >= n is dummy-to-dummy with cost 0.0

    substitutions.sort(key=lambda item: (item["cost"], item["from"], item["to"]))
    additions = [item["concept"] for item in addition_details]
    removals = [item["concept"] for item in removal_details]
    transf = [[item["from"], item["to"]] for item in substitutions]

    # Match NickSpanos55/v-cece get_local_edits() decompose convention:
    added_objs = list(additions) + [item["to"] for item in substitutions]
    removed_objs = list(removals) + [item["from"] for item in substitutions]

    return {
        "substitutions": substitutions,
        "additions": additions,
        "addition_details": addition_details,
        "removals": removals,
        "removal_details": removal_details,
        "preserved": preserved,
        "transf": transf,
        "added_objs": added_objs,
        "removed_objs": removed_objs,
        "distance_metric": distance_metric,
        "total_cost": round(total_cost, 4),
    }


def retrieve_closest_reference(
    source_concepts: list[str],
    reference_dataset: list[dict[str, Any]],
    target_label: str,
    distance_metric: str = "wordnet_shortest_path",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retrieve the target-class reference instance minimizing WordNet Hungarian edit distance."""
    target_candidates = [
        entry
        for entry in reference_dataset
        if str(entry.get("label")) == str(target_label) and entry.get("concepts")
    ]
    if not target_candidates:
        raise VCECEConceptError(
            f"Reference dataset contains no annotated instances for target label '{target_label}'."
        )

    best_entry: dict[str, Any] | None = None
    best_plan: dict[str, Any] | None = None
    best_cost = float("inf")

    for entry in target_candidates:
        plan = find_conceptual_edits(
            source_concepts,
            list(entry["concepts"]),
            distance_metric=distance_metric,
        )
        if plan["total_cost"] < best_cost:
            best_cost = plan["total_cost"]
            best_entry = entry
            best_plan = plan

    if best_entry is None or best_plan is None:
        raise VCECEConceptError("Failed to find a closest target reference candidate.")
    return best_entry, best_plan


def compute_global_concept_importance(
    reference_dataset: list[dict[str, Any]],
    source_label: str,
    target_label: str,
    *,
    normalize: bool = False,
    distance_metric: str = "wordnet_shortest_path",
) -> dict[str, float]:
    """Compute empirical global concept importance from concept-edit occurrences.

    Matches ``cece.xDataset.global_explanation`` (lines 137-182 of ``app/cece/xDataset.py``) and
    ``V-CECE-Global-Local-VG.ipynb`` ``global_explanations``:
      - For each reference instance in ``source_label``, finds its closest counterfactual
        reference in ``target_label`` and decomposes the optimal edits into additions (+1),
        removals (-1), and transformation differences (obj1 - obj2 -> -1, obj2 - obj1 -> +1).
      - Filters out WordNet synset identifiers containing ``"."`` so only surface object concepts
        remain, sorted by ``abs(weight)`` descending.
      - By default (``normalize=False``), returns the exact raw integer counts produced by
        ``cece.xDataset.global_explanation``; when ``normalize=True``, divides by the number of
        source instances.
    """
    source_entries = [
        entry
        for entry in reference_dataset
        if str(entry.get("label")) == str(source_label) and entry.get("concepts")
    ]
    target_entries = [
        entry
        for entry in reference_dataset
        if str(entry.get("label")) == str(target_label) and entry.get("concepts")
    ]
    if not source_entries or not target_entries:
        return {}

    edit_counts: Counter[str] = Counter()
    for src_entry in source_entries:
        _, plan = retrieve_closest_reference(
            list(src_entry["concepts"]),
            target_entries,
            target_label=target_label,
            distance_metric=distance_metric,
        )
        for added in plan["additions"]:
            if "." not in added:
                edit_counts[added] += 1
        for removed in plan["removals"]:
            if "." not in removed:
                edit_counts[removed] -= 1
        for sub in plan["substitutions"]:
            c1, c2 = sub["from"], sub["to"]
            if c1 != c2:
                if "." not in c1:
                    edit_counts[c1] -= 1
                if "." not in c2:
                    edit_counts[c2] += 1

    scale = float(len(source_entries)) if normalize else 1.0
    ordered_items = sorted(edit_counts.items(), key=lambda item: abs(item[1]), reverse=True)
    return {
        concept: round(count / scale, 4)
        for concept, count in ordered_items
        if count != 0 and "." not in concept
    }


def order_conceptual_edits(
    plan: dict[str, Any],
    source_label: str,
    target_label: str,
    ordering: str = "global_local",
    global_importance: dict[str, float] | None = None,
    max_steps: int | None = None,
) -> list[dict[str, Any]]:
    """Order conceptual edits using Global or Local-Global ordering (Sections 3.2 & 4).

    - ``global``: ranks all non-zero global concept edits by |I_global(c)| descending.
    - ``global_local``: ranks the image-specific edits (added_objs + removed_objs) by
      |I_global(c)| descending without any fixed substitution-first priority (using +0.1 / -0.1
      only when an image-specific edit has no empirical global entry), then appends remaining
      non-zero global edits, matching NickSpanos55/v-cece ``edit_global_edits``.
    - ``local``: returns the unranked candidate operations for per-step VLM selection.
    """
    mode = (ordering or "global_local").strip().lower()
    if mode not in SUPPORTED_ORDERINGS:
        raise VCECEError(f"Unsupported ordering '{ordering}'. Choose from {SUPPORTED_ORDERINGS}.")

    global_edits = dict(global_importance or {})
    added_objs = list(plan.get("added_objs") or [])
    removed_objs = list(plan.get("removed_objs") or [])

    if not added_objs and not removed_objs and not global_edits:
        return []

    steps: list[dict[str, Any]] = []

    if mode in ("global_local", "global"):
        sorted_edits: list[tuple[str, float]] = []
        if mode == "global_local":
            local_scores: dict[str, float] = {}
            for e in added_objs + removed_objs:
                if e in global_edits and global_edits[e] != 0:
                    v = float(global_edits[e])
                elif e in removed_objs:
                    v = -0.1
                else:
                    v = 0.1
                local_scores[e] = v
            sorted_edits = sorted(
                local_scores.items(),
                key=lambda item: abs(item[1]),
                reverse=True,
            )
            for concept, weight in sorted(
                global_edits.items(), key=lambda item: abs(item[1]), reverse=True
            ):
                if weight == 0 or concept in local_scores:
                    continue
                sorted_edits.append((concept, float(weight)))
        else:
            sorted_edits = [
                (concept, float(weight))
                for concept, weight in sorted(
                    global_edits.items(), key=lambda item: abs(item[1]), reverse=True
                )
                if weight != 0
            ]

        for concept, weight in sorted_edits:
            if weight < 0:
                if concept in added_objs:
                    continue
                steps.append(
                    {
                        "action": "remove",
                        "source_concept": concept,
                        "target_concept": None,
                        "importance": round(weight, 4),
                        "cost": next(
                            (
                                item["cost"]
                                for item in plan.get("removal_details", [])
                                if item["concept"] == concept
                            ),
                            next(
                                (
                                    item["cost"]
                                    for item in plan.get("substitutions", [])
                                    if item["from"] == concept
                                ),
                                0.0,
                            ),
                        ),
                        "description": f"Remove '{concept}'",
                    }
                )
            elif weight > 0:
                if concept in removed_objs:
                    continue
                steps.append(
                    {
                        "action": "add",
                        "source_concept": None,
                        "target_concept": concept,
                        "importance": round(weight, 4),
                        "cost": next(
                            (
                                item["cost"]
                                for item in plan.get("addition_details", [])
                                if item["concept"] == concept
                            ),
                            next(
                                (
                                    item["cost"]
                                    for item in plan.get("substitutions", [])
                                    if item["to"] == concept
                                ),
                                0.0,
                            ),
                        ),
                        "description": f"Add '{concept}'",
                    }
                )
    else:
        # Local candidate pool (before per-step VLM selection in the edit loop)
        steps.extend(
            {
                "action": "replace",
                "source_concept": sub["from"],
                "target_concept": sub["to"],
                "importance": 0.0,
                "cost": float(sub["cost"]),
                "description": f"Replace '{sub['from']}' with '{sub['to']}'",
            }
            for sub in plan.get("substitutions", [])
        )
        steps.extend(
            {
                "action": "add",
                "source_concept": None,
                "target_concept": item["concept"],
                "importance": 0.0,
                "cost": float(item["cost"]),
                "description": f"Add '{item['concept']}'",
            }
            for item in plan.get("addition_details", [])
        )
        steps.extend(
            {
                "action": "remove",
                "source_concept": item["concept"],
                "target_concept": None,
                "importance": 0.0,
                "cost": float(item["cost"]),
                "description": f"Remove '{item['concept']}'",
            }
            for item in plan.get("removal_details", [])
        )

    if max_steps is not None and max_steps > 0:
        return steps[:max_steps]
    return steps


def prompt_single_step(
    current_objects: list[str],
    added_objects: list[str],
    removed_objects: list[str],
) -> str:
    """V-CECE single-step local-ordering prompt requesting structured JSON output."""
    return (
        f"Current objects in the image: {current_objects}.\n"
        f"Candidate objects to add: {added_objects}.\n"
        f"Candidate objects to remove: {removed_objects}.\n"
        "Choose the single most impactful next edit on this image from the candidates above. "
        "Return ONLY a valid JSON object with keys 'action', 'primary', and 'secondary':\n"
        '  {"action": "add", "primary": "<object_from_added>", '
        '"secondary": "<existing_object_or_region_in_image_to_replace>"}\n'
        '  {"action": "remove", "primary": "<object_from_removed>", '
        '"secondary": "<appropriate_background_to_fill>"}\n'
        '  {"action": "replace", "primary": "<object_from_removed>", '
        '"secondary": "<object_from_added>"}'
    )


def prompt_remove_object(obj: str) -> str:
    """Official V-CECE context-aware removal prompt asking the VLM what background replaces obj."""
    return (
        f"Look at the image. If the object '{obj}' is removed from its location, "
        "what natural background or surface should replace it so the scene remains realistic? "
        "Return ONLY the short noun phrase for the replacement background (2 to 5 words)."
    )


def prompt_add_object(obj: str) -> str:
    """Official V-CECE context-aware insertion prompt asking where obj should be placed."""
    return (
        f"Look at the image. Which existing visible region or background element should be "
        f"selected as the detection target to naturally insert '{obj}' into this scene? "
        "Return ONLY the short noun phrase of the existing region/object to replace (1 to 4 words)."
    )


def _pil_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_reply_text(reply: Any) -> str:
    content = getattr(reply, "content", "")
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
        return "\n".join(p for p in text_parts if p).strip()
    return str(content or "").strip()


def default_vlm_query(
    prompt: str,
    image: Image.Image,
    *,
    vlm_model: str = "",
    temperature: float = 0.0,
) -> str:
    """Query the configured (or explicitly pinned) LLM with an image and text prompt.

    If the active LLM is text-only (e.g. GPT-OSS 120B), falls back cleanly to a text-only
    query so V-CECE-VLM can propose candidate concepts and let GroundingDINO visually ground them.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    from src.agent.llm_factory import create_llm
    from src.agent.thread_context import is_known_text_only_model, is_unsupported_multimodal_error

    llm_kwargs: dict[str, Any] = {"reasoning": False, "temperature": temperature}
    if vlm_model.strip():
        llm_kwargs["model"] = vlm_model.strip()

    llm = create_llm(**llm_kwargs)
    sys_msg = SystemMessage(content="Follow the output format instructions strictly.")
    text_only_mode = (not vlm_model.strip()) and is_known_text_only_model()

    if not text_only_mode:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        try:
            reply = llm.invoke(
                [
                    sys_msg,
                    HumanMessage(
                        content=[
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ]
                    ),
                ]
            )
            return _extract_reply_text(reply)
        except Exception as exc:
            if not is_unsupported_multimodal_error(exc):
                raise

    text_prompt = (
        prompt + "\n\n(Note: Image pixels are unavailable to you because this LLM is text-only; "
        "propose concrete, visually detectable singular English WordNet nouns typical of the "
        "described classes so an external visual object detector can ground them on the image.)"
    )
    reply = llm.invoke([sys_msg, HumanMessage(content=text_prompt)])
    return _extract_reply_text(reply)


def _parse_local_step_payload(raw: str) -> tuple[str, str, str]:
    """Parse and validate a VLM local edit response from JSON object, JSON array, or Python list."""
    text = raw.strip()
    parsed: Any = None

    # 1. Try JSON object {"action": ..., "primary": ..., "secondary": ...}
    obj_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if obj_match:
        try:
            obj = json.loads(obj_match.group(0))
            if isinstance(obj, dict) and "action" in obj:
                parsed = [
                    obj.get("action"),
                    obj.get("primary") or obj.get("target") or obj.get("source"),
                    obj.get("secondary") or obj.get("context") or obj.get("replacement"),
                ]
        except Exception:
            parsed = None

    # 2. Try JSON array or Python literal list ['action', 'arg1', 'arg2']
    if parsed is None:
        list_match = re.search(r"\[[^\]]+\]", text)
        candidate = (
            list_match.group(0)
            if list_match
            else text.split("-")[0].strip().splitlines()[0].strip()
        )
        try:
            parsed = json.loads(candidate)
        except Exception:
            try:
                parsed = ast.literal_eval(candidate)
            except Exception as exc:
                raise VCECEError(
                    f"VLM local step output could not be parsed as JSON or 3-element list: {raw!r}"
                ) from exc

    if not isinstance(parsed, (list, tuple)) or len(parsed) < 3:
        raise VCECEError(f"VLM local step must contain 3 elements [action, arg1, arg2]: {parsed!r}")

    action = str(parsed[0] or "").strip().lower()
    arg1 = _normalize_term(str(parsed[1] or ""))
    arg2 = _normalize_term(str(parsed[2] or ""))
    if action not in {"add", "remove", "replace"} or not arg1 or not arg2:
        raise VCECEError(f"Invalid VLM local edit tuple: {parsed!r}")
    return action, arg1, arg2


def vlm_select_local_step(
    image: Image.Image,
    current_objects: list[str],
    added_objects: list[str],
    removed_objects: list[str],
    vlm_fn: Callable[[str, Image.Image], str] | None = None,
    *,
    max_retries: int = 2,
) -> tuple[str, str, str]:
    """Query the VLM on the current image to pick the next edit step with retry validation."""
    query_fn = vlm_fn or default_vlm_query
    base_prompt = prompt_single_step(current_objects, added_objects, removed_objects)
    last_error: Exception | None = None
    prompt = base_prompt

    def _try_once(cur_prompt: str) -> tuple[tuple[str, str, str] | None, Exception | None]:
        try:
            raw = query_fn(cur_prompt, image)
            action, arg1, arg2 = _parse_local_step_payload(raw)
            if action == "add" and not added_objects:
                raise VCECEError("VLM chose 'add' but no candidate objects to add remain.")
            if action == "remove" and not removed_objects:
                raise VCECEError("VLM chose 'remove' but no candidate objects to remove remain.")
            if action == "add" and arg1 not in added_objects:
                raise VCECEError(
                    f"VLM chose add target '{arg1}' outside candidate "
                    f"added_objects {added_objects}."
                )
            if action == "remove" and arg1 not in removed_objects:
                raise VCECEError(
                    f"VLM chose remove target '{arg1}' outside candidate "
                    f"removed_objects {removed_objects}."
                )
            if action == "replace":
                if removed_objects and arg1 not in removed_objects:
                    raise VCECEError(
                        f"VLM chose replace source '{arg1}' outside "
                        f"removed_objects {removed_objects}."
                    )
                if added_objects and arg2 not in added_objects:
                    raise VCECEError(
                        f"VLM chose replace target '{arg2}' outside added_objects {added_objects}."
                    )
            return (action, arg1, arg2), None
        except Exception as exc:
            return None, exc

    for _attempt in range(max(1, int(max_retries) + 1)):
        chosen, err = _try_once(prompt)
        if chosen is not None:
            return chosen
        last_error = err
        prompt = (
            f"{base_prompt}\n\nYour previous response was invalid ({err}). "
            "Respond with ONLY a valid JSON object matching the schema."
        )

    raise VCECEError(f"VLM local step selection failed after retries: {last_error}") from last_error


def match_detected_concepts(candidates: list[str], detected_labels: list[str]) -> list[str]:
    """Return the candidates that appear as whole words in a detector's labels.

    Matching is by whole word (an optional plural ``s``/``es`` is allowed), so ``cat`` matches
    ``cat`` or ``cats`` but not ``catamaran``. An empty result means nothing was detected.
    """
    labels = [str(label).lower() for label in detected_labels if str(label).strip()]
    matched: list[str] = []
    for concept in candidates:
        pattern = re.compile(rf"(?<![a-z0-9]){re.escape(concept.lower())}(?:e?s)?(?![a-z0-9])")
        if any(pattern.search(label) for label in labels):
            matched.append(concept)
    return matched


def _filter_resolvable_wordnet_nouns(terms: list[Any]) -> tuple[list[str], list[str]]:
    """Return (valid_nouns, rejected_terms) after verifying WordNet noun-synset resolution."""
    valid: list[str] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for item in terms:
        norm = _normalize_term(str(item))
        if not norm or norm in seen:
            continue
        try:
            resolve_noun_synset(norm)
            valid.append(norm)
            seen.add(norm)
        except VCECEConceptError:
            rejected.append(norm)
    return valid, rejected


def extract_concepts_via_vlm(
    image: Image.Image,
    source_label: str,
    target_label: str,
    vlm_fn: Callable[[str, Image.Image], str] | None = None,
    max_retries: int = 2,
) -> tuple[list[str], list[str]]:
    """Extract WordNet-validated source S(x) and target T(L*) concepts via VLM (V-CECE-VLM)."""
    query_fn = vlm_fn or default_vlm_query
    base_prompt = (
        f"This image is classified as '{source_label}'. We need conceptual counterfactual edits "
        f"toward target class '{target_label}'. Return ONLY a JSON object with keys "
        '"source_concepts" (list of concrete singular English WordNet noun concepts visible in the '
        f'image) and "target_concepts" (list of concrete singular English WordNet noun concepts '
        f'characteristic of "{target_label}").'
    )
    attempts = max(1, int(max_retries) + 1)
    last_error: Exception | None = None
    correction_note = ""

    def _try_extract(note: str) -> tuple[tuple[list[str], list[str]] | None, Exception | None]:
        try:
            raw = query_fn(base_prompt + note, image)
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                raise ValueError(f"VLM did not return JSON: {raw!r}")
            parsed = json.loads(match.group(0))
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            src_valid, src_bad = _filter_resolvable_wordnet_nouns(
                parsed.get("source_concepts") or []
            )
            tgt_valid, tgt_bad = _filter_resolvable_wordnet_nouns(
                parsed.get("target_concepts") or []
            )
            if not src_valid or not tgt_valid:
                bad_all = src_bad + tgt_bad
                raise ValueError(
                    "VLM returned empty or unresolvable WordNet noun concepts "
                    f"(unresolvable={bad_all!r})."
                )
            return (src_valid, tgt_valid), None
        except Exception as exc:
            return None, exc

    for attempt_idx in range(attempts):
        extracted, err = _try_extract(correction_note)
        if extracted is not None:
            return extracted
        last_error = err
        correction_note = (
            f"\n\n[Retry {attempt_idx + 1}: Previous response was invalid ({err}). "
            "Respond ONLY with valid JSON using simple singular English nouns present in "
            'WordNet, e.g. {"source_concepts": ["cat", "whisker"], '
            '"target_concepts": ["dog", "collar"]}.]'
        )

    raise VCECEConceptError(f"V-CECE-VLM concept extraction failed: {last_error}") from last_error


class WebUIReplacerEditor:
    """External AUTOMATIC1111 WebUI Replacer editor (GroundingDINO + HQ-SAM + SD 1.5 Inpainting).

    Expected server setup (matching ``NickSpanos55/v-cece/editor.py``):
      - AUTOMATIC1111 ``stable-diffusion-webui`` launched with ``--api``
      - Extension: ``light-and-ray/sd-webui-replacer`` (exposing ``POST /replacer``)
      - Checkpoints:
          * Inpainting: ``botp/stable-diffusion-v1-5-inpainting`` (``sd-v1-5-inpainting``)
          * SAM: ``lkeab/hq-sam`` (``sam_hq_vit_h.pth``)
          * GroundingDINO: ``groundingdino_swib_cogcoor.pth`` (v0.1.0-alpha2)
      - Request JSON schema (``POST {webui_url}/replacer``):
          * ``input_image`` (base64 PNG), ``detection_prompt`` (str), ``positive_prompt`` (str),
            ``negative_prompt`` (str), ``extra_include`` (``["mask"]``),
            ``sd_model_checkpoint`` (``"sd-v1-5-inpainting"``),
            ``sampler_name`` (``"DPM++ 2M SDE"``),
            ``mask_blur`` (10), ``cfg_scale`` (10.0), ``denoise`` (1.0), ``steps`` (40),
            ``use_hires_fix`` (True)
      - Response JSON schema:
          * ``{"images": ["<edited_png_b64>"], "extra_images": ["<mask_png_b64>"]}``
    """

    negative_prompt = (
        "cartoon, unrealistic proportions, blurry edges, low detail, "
        "overexposed lighting, distorted shapes"
    )

    def __init__(self, config: VCECEConfig):
        if not config.webui_url.strip():
            raise VCECEGeneratorError("VCECE_WEBUI_URL is not configured.")
        self.config = config

    def edit(
        self,
        image: Image.Image,
        detection_prompt: str,
        positive_prompt: str,
        attribution_mask: Image.Image | None = None,
    ) -> tuple[Image.Image, Image.Image]:
        import httpx

        payload: dict[str, Any] = {
            "input_image": _pil_to_base64(image.convert("RGB")),
            "detection_prompt": detection_prompt,
            "positive_prompt": positive_prompt,
            "negative_prompt": self.negative_prompt,
            "extra_include": ["mask"],
            "sd_model_checkpoint": self.config.sd_checkpoint,
            "sampler_name": self.config.sampler_name,
            "mask_blur": self.config.mask_blur,
            "cfg_scale": self.config.cfg_scale,
            "denoise": self.config.denoise_strength,
            "steps": self.config.denoising_steps,
            "use_hires_fix": self.config.use_hires_fix,
        }
        if attribution_mask is not None:
            payload["custom_mask"] = _pil_to_base64(attribution_mask.convert("L"))

        url = self.config.webui_url.rstrip("/") + "/replacer"
        try:
            response = httpx.post(url, json=payload, timeout=120.0)
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise VCECEGeneratorError(
                f"AUTOMATIC1111 WebUI Replacer request to '{url}' failed: {exc}"
            ) from exc

        images = data.get("images") or []
        if not images:
            raise VCECEGeneratorError("AUTOMATIC1111 WebUI Replacer returned no edited image.")

        edited = Image.open(io.BytesIO(base64.b64decode(images[0]))).convert("RGB")
        extra = data.get("extra_images") or []
        if extra:
            mask = Image.open(io.BytesIO(base64.b64decode(extra[0]))).convert("L")
        elif attribution_mask is not None:
            mask = attribution_mask.convert("L")
        else:
            raise VCECEGeneratorError("AUTOMATIC1111 WebUI Replacer returned no segmentation mask.")
        return edited, mask


_LOCAL_EDITOR_CACHE: dict[tuple[str, str, str, str, bool], LocalDiffusersEditor] = {}
_LOCAL_EDITOR_LOCK = threading.Lock()


class LocalDiffusersEditor:
    """Local GroundingDINO + SAM + Stable Diffusion v1.5 Inpainting (DPM++ 2M SDE, 40 steps)."""

    negative_prompt = (
        "cartoon, unrealistic proportions, blurry edges, low detail, "
        "overexposed lighting, distorted shapes"
    )

    @classmethod
    def get_cached(cls, config: VCECEConfig) -> LocalDiffusersEditor:
        key = (
            config.diffusion_model,
            config.grounding_dino_model,
            config.sam_model,
            config.device,
            bool(config.local_files_only),
        )
        with _LOCAL_EDITOR_LOCK:
            editor = _LOCAL_EDITOR_CACHE.get(key)
            if editor is None:
                editor = cls(config)
                _LOCAL_EDITOR_CACHE[key] = editor
            else:
                editor.config = config
            return editor

    def __init__(self, config: VCECEConfig):
        if not config.diffusion_model.strip():
            raise VCECEGeneratorError("VCECE_DIFFUSION_MODEL is not configured.")
        self.config = config
        self._inpaint_pipe: Any = None
        self._dino_processor: Any = None
        self._dino_model: Any = None
        self._sam_processor: Any = None
        self._sam_model: Any = None

    def _resolve_device(self) -> str:
        import torch

        device = self.config.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return device

    def _load_inpaint_pipeline(self):
        if self._inpaint_pipe is not None:
            return self._inpaint_pipe
        try:
            import torch
            from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline
        except ImportError as exc:
            raise VCECEGeneratorError(
                "The 'diffusers' package is required for LocalDiffusersEditor."
            ) from exc

        try:
            device = self._resolve_device()
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            pipe = StableDiffusionInpaintPipeline.from_pretrained(
                self.config.diffusion_model,
                torch_dtype=dtype,
                local_files_only=self.config.local_files_only,
                safety_checker=None,
                requires_safety_checker=False,
            )
            # Enforce DPM++ 2M SDE scheduler as in Section 4 of V-CECE
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                algorithm_type="sde-dpmsolver++",
                use_karras_sigmas=True,
            )
            if device.startswith("cuda"):
                try:
                    # Keep peak VRAM ~2.2 GB so diffusion fits alongside large LLMs.
                    pipe.enable_model_cpu_offload()
                except Exception:
                    pipe = pipe.to(device)
            else:
                pipe = pipe.to(device)
            self._inpaint_pipe = pipe
            return pipe
        except Exception as exc:
            raise VCECEGeneratorError(
                "Could not load Stable Diffusion Inpainting model "
                f"'{self.config.diffusion_model}': {exc}"
            ) from exc

    def _ensure_dino(self):
        if self._dino_model is not None:
            return
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise VCECEGeneratorError(
                "The 'transformers' package with GroundingDINO support is required."
            ) from exc
        self._dino_processor = AutoProcessor.from_pretrained(
            self.config.grounding_dino_model,
            local_files_only=self.config.local_files_only,
        )
        self._dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.config.grounding_dino_model,
            local_files_only=self.config.local_files_only,
        )

    def _ensure_sam(self):
        if self._sam_model is not None:
            return
        try:
            from transformers import SamModel, SamProcessor
        except ImportError as exc:
            raise VCECEGeneratorError(
                "The 'transformers' package with SAM support is required."
            ) from exc
        self._sam_processor = SamProcessor.from_pretrained(
            self.config.sam_model,
            local_files_only=self.config.local_files_only,
        )
        self._sam_model = SamModel.from_pretrained(
            self.config.sam_model,
            local_files_only=self.config.local_files_only,
        )

    def _run_dino_detect(
        self, image: Image.Image, text_query: str, threshold: float = 0.25
    ) -> dict[str, Any]:
        import inspect

        import torch

        self._ensure_dino()
        device = self._resolve_device()
        self._dino_model.to(device)
        try:
            inputs = self._dino_processor(images=image, text=text_query, return_tensors="pt").to(
                device
            )
            with torch.no_grad():
                outputs = self._dino_model(**inputs)
            post_fn = self._dino_processor.post_process_grounded_object_detection
            sig_params = inspect.signature(post_fn).parameters
            thresh_key = "threshold" if "threshold" in sig_params else "box_threshold"
            return post_fn(
                outputs,
                inputs.input_ids,
                **{
                    thresh_key: threshold,
                    "text_threshold": threshold,
                    "target_sizes": [image.size[::-1]],
                },
            )[0]
        finally:
            if device.startswith("cuda"):
                self._dino_model.to("cpu")
                torch.cuda.empty_cache()

    def detect_visible_concepts(
        self, image: Image.Image, candidates: list[str], threshold: float = 0.20
    ) -> list[str]:
        """Use GroundingDINO to verify which candidate concepts are visually present in image."""
        cleaned = [_normalize_term(c) for c in candidates if _normalize_term(c)]
        if not cleaned:
            return []
        text_query = ". ".join(cleaned) + "."
        results = self._run_dino_detect(image.convert("RGB"), text_query, threshold=threshold)
        raw_labels = results.get("text_labels") or results.get("labels") or []
        return match_detected_concepts(cleaned, [str(lbl) for lbl in raw_labels])

    def _extract_grounding_sam_mask(self, image: Image.Image, detection_prompt: str) -> Image.Image:
        import torch

        try:
            text_query = detection_prompt.strip().lower()
            if not text_query.endswith("."):
                text_query = f"{text_query}."

            results = self._run_dino_detect(image, text_query, threshold=0.25)
            boxes = results["boxes"].detach().cpu().tolist()
            if not boxes:
                results = self._run_dino_detect(image, text_query, threshold=0.15)
                boxes = results["boxes"].detach().cpu().tolist()
            if not boxes:
                raise VCECEGeneratorError(
                    f"GroundingDINO detected no region for detection_prompt='{detection_prompt}'."
                )

            self._ensure_sam()
            device = self._resolve_device()
            self._sam_model.to(device)
            try:
                sam_inputs = self._sam_processor(
                    image, input_boxes=[boxes], return_tensors="pt"
                ).to(device)
                with torch.no_grad():
                    sam_outputs = self._sam_model(**sam_inputs)
                masks = self._sam_processor.image_processor.post_process_masks(
                    sam_outputs.pred_masks.cpu(),
                    sam_inputs["original_sizes"].cpu(),
                    sam_inputs["reshaped_input_sizes"].cpu(),
                )[0]
            finally:
                if device.startswith("cuda"):
                    self._sam_model.to("cpu")
                    torch.cuda.empty_cache()

            combined = masks[:, 0, :, :].any(dim=0).numpy().astype(np.uint8) * 255
            mask_pil = Image.fromarray(combined, mode="L")
            if self.config.mask_blur > 0:
                mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=self.config.mask_blur))
            return mask_pil
        except VCECEGeneratorError:
            raise
        except Exception as exc:
            raise VCECEGeneratorError(
                f"GroundingDINO + SAM mask extraction failed for '{detection_prompt}': {exc}"
            ) from exc

    def edit(
        self,
        image: Image.Image,
        detection_prompt: str,
        positive_prompt: str,
        attribution_mask: Image.Image | None = None,
    ) -> tuple[Image.Image, Image.Image]:
        rgb = image.convert("RGB")
        if attribution_mask is not None:
            mask = attribution_mask.convert("L").resize(rgb.size, Image.Resampling.BILINEAR)
            if self.config.mask_blur > 0:
                mask = mask.filter(ImageFilter.GaussianBlur(radius=self.config.mask_blur))
        else:
            mask = self._extract_grounding_sam_mask(rgb, detection_prompt)

        pipe = self._load_inpaint_pipeline()
        sd_size = (512, 512)
        rgb_sd = rgb.resize(sd_size, Image.Resampling.BICUBIC)
        mask_sd = mask.resize(sd_size, Image.Resampling.BILINEAR)
        try:
            out = pipe(
                prompt=positive_prompt,
                negative_prompt=self.negative_prompt,
                image=rgb_sd,
                mask_image=mask_sd,
                height=sd_size[1],
                width=sd_size[0],
                num_inference_steps=self.config.denoising_steps,
                guidance_scale=self.config.cfg_scale,
                strength=self.config.denoise_strength,
            )
            edited = out.images[0].convert("RGB").resize(rgb.size, Image.Resampling.BICUBIC)
            return edited, mask
        except Exception as exc:
            raise VCECEGeneratorError(f"Stable Diffusion Inpainting failed: {exc}") from exc


def load_reference_dataset(path: str | Path | None) -> list[dict[str, Any]]:
    """Load an annotated reference concept dataset from JSON or CSV."""
    if not path:
        return []
    file_path = Path(path)
    if not file_path.exists():
        return []

    if file_path.suffix.lower() == ".json":
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("instances"), list):
            return data["instances"]
        return []

    if file_path.suffix.lower() == ".csv":
        import csv

        rows: list[dict[str, Any]] = []
        with file_path.open(encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "concepts" not in reader.fieldnames:
                return []
            for idx, row in enumerate(reader):
                raw_concepts = row.get("concepts") or ""
                if raw_concepts.strip().startswith("["):
                    concepts = json.loads(raw_concepts)
                else:
                    concepts = [c.strip() for c in raw_concepts.split(";") if c.strip()]
                label = row.get("label") or row.get("target") or row.get("class")
                if concepts and label is not None:
                    rows.append(
                        {
                            "image_id": row.get("image_id") or str(idx),
                            "concepts": concepts,
                            "label": str(label),
                        }
                    )
        return rows
    return []


class VCECEExplainer:
    """V-CECE, V-CECE-Repro, V-CECE-VLM, and V-CECE-Attribution visual counterfactual explainer."""

    def __init__(
        self,
        config: VCECEConfig | None = None,
        editor: Any | None = None,
        vlm_fn: Callable[[str, Image.Image], str] | None = None,
    ):
        config = config or VCECEConfig()
        self.config = replace(
            config,
            variant=str(config.variant or "").strip().lower(),
            ordering=str(config.ordering or "").strip().lower(),
        )
        if self.config.ordering not in SUPPORTED_ORDERINGS:
            raise VCECEError(
                f"Unsupported V-CECE ordering '{config.ordering}'. "
                f"Choose from {SUPPORTED_ORDERINGS}."
            )
        if self.config.variant not in SUPPORTED_VARIANTS:
            raise VCECEError(
                f"Unsupported V-CECE variant '{self.config.variant}'. "
                f"Choose from {SUPPORTED_VARIANTS}."
            )
        if self.config.distance_metric not in SUPPORTED_DISTANCE_METRICS:
            raise VCECEError(
                f"Unsupported distance_metric '{self.config.distance_metric}'. "
                f"Choose from {SUPPORTED_DISTANCE_METRICS}."
            )
        if self.config.variant == "v_cece_repro" and (
            self.config.sd_checkpoint != "sd-v1-5-inpainting"
            or self.config.sampler_name != "DPM++ 2M SDE"
            or self.config.denoising_steps != 40
            or self.config.cfg_scale != 10.0
            or self.config.denoise_strength != 1.0
            or self.config.mask_blur != 10
            or not self.config.use_hires_fix
        ):
            raise VCECEError(
                "Strict 'v_cece_repro' mode requires the paper's exact diffusion settings: "
                "sd_checkpoint='sd-v1-5-inpainting', sampler_name='DPM++ 2M SDE', "
                "denoising_steps=40, cfg_scale=10.0, denoise_strength=1.0, mask_blur=10, "
                "use_hires_fix=True."
            )
        self._editor = editor
        self._vlm_fn = vlm_fn

    def _effective_vlm_fn(self) -> Callable[[str, Image.Image], str]:
        if self._vlm_fn is not None:
            return self._vlm_fn
        if self.config.variant == "v_cece_repro" and not self.config.vlm_model.strip():
            raise VCECEError(
                "Strict 'v_cece_repro' mode requires an explicitly pinned vlm_model "
                "(e.g. VCECE_VLM_MODEL='Qwen/Qwen3.8-27B' or "
                "'anthropic.claude-3-5-sonnet-20241022-v2:0')."
            )

        def _query(prompt: str, image: Image.Image) -> str:
            return default_vlm_query(
                prompt,
                image,
                vlm_model=self.config.vlm_model,
                temperature=self.config.vlm_temperature,
            )

        return _query

    def _resolve_editor(self) -> Any:
        if self._editor is not None:
            return self._editor
        if self.config.webui_url.strip():
            return WebUIReplacerEditor(self.config)
        if self.config.diffusion_model.strip():
            return LocalDiffusersEditor.get_cached(self.config)
        raise VCECEGeneratorError(
            "No diffusion image editor is configured for V-CECE. Set VCECE_WEBUI_URL "
            "(for AUTOMATIC1111 Replacer with GroundingDINO + SAM + SD 1.5 Inpainting) or "
            "VCECE_DIFFUSION_MODEL (for LocalDiffusersEditor)."
        )

    def _query_vlm_context(
        self, prompt: str, image: Image.Image, fallback: str
    ) -> tuple[str, bool]:
        """Return ``(answer, used_fallback)``; callers must report a used fallback."""
        query_fn = self._effective_vlm_fn()
        try:
            lines = query_fn(prompt, image).strip().splitlines()
            response = lines[0].strip(" \"'.`") if lines else ""
            if response:
                return response, False
            if self.config.variant == "v_cece_repro":
                raise VCECEError(
                    "VLM returned an empty context response in strict v_cece_repro mode."
                )
            return fallback, True
        except VCECEError:
            raise
        except Exception as exc:
            if self._vlm_fn is not None or self.config.variant == "v_cece_repro":
                raise VCECEError(f"VLM context query failed: {exc}") from exc
            return fallback, True

    def _verify_visual_edit(
        self,
        edited_image: Image.Image,
        action: str,
        concept: str,
    ) -> bool:
        """Optionally verify via VLM whether an edit added or removed the concept visually."""
        if not self.config.verify_edits_visually:
            return True
        query_fn = self._effective_vlm_fn()
        question = f"Is '{concept}' clearly visible in this image? Reply ONLY 'yes' or 'no'."
        ans = query_fn(question, edited_image).strip().lower()
        is_present = ans.startswith("y") or '"yes"' in ans
        return (not is_present) if action == "remove" else is_present

    def explain(
        self,
        model: Any,
        tensor: Any,
        target_label: str,
        class_labels: list[str] | None,
        original_image: Image.Image | None = None,
        preprocessing: dict[str, Any] | None = None,
        transform_info: dict[str, Any] | None = None,
        source_concepts: list[str] | None = None,
        target_concepts: list[str] | None = None,
        reference_dataset: list[dict[str, Any]] | None = None,
        global_importance: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Run the V-CECE conceptual matching and diffusion editing verification pipeline."""
        import torch

        from src.models.instance_store import prepare_pil_image_with_info
        from src.xai.image import ImageExplainer, project_heatmap_to_original

        labels = [str(label) for label in (class_labels or getattr(model, "classes_", None) or [])]
        try:
            if hasattr(model, "eval"):
                model.eval()
            with torch.no_grad():
                logits = model(tensor)
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)
                probs = torch.softmax(logits.float(), dim=1)[0].detach().cpu().numpy()
        except Exception as exc:
            return {
                "error": f"Image prediction failed before V-CECE could start: {exc}",
                "modality": "image",
                "method": self.config.variant,
            }

        if not labels:
            labels = [f"class_{i}" for i in range(len(probs))]

        if str(target_label) not in labels:
            return {
                "error": f"Target label '{target_label}' not found in model classes: {labels}",
                "modality": "image",
                "method": self.config.variant,
            }

        actual_idx = int(np.argmax(probs))
        target_idx = labels.index(str(target_label))
        actual_label = labels[actual_idx]
        orig_target_prob = float(probs[target_idx])
        orig_actual_prob = float(probs[actual_idx])

        image_explainer = ImageExplainer()
        if original_image is None:
            arr = image_explainer._tensor_to_numpy(tensor)
            if arr is None:
                return {
                    "error": "Could not decode image tensor for V-CECE.",
                    "modality": "image",
                    "method": self.config.variant,
                }
            original_image = Image.fromarray(arr).convert("RGB")
        else:
            original_image = original_image.convert("RGB")

        base_payload: dict[str, Any] = {
            "modality": "image",
            "method": self.config.variant,
            "variant": self.config.variant,
            "distance_metric": self.config.distance_metric,
            "vlm_model_used": self.config.vlm_model
            or ("injected_callable" if self._vlm_fn else "runtime_default"),
            "original_prediction": actual_label,
            "target_label": labels[target_idx],
            "original_probability": round(orig_actual_prob, 4),
            "target_probability_before": round(orig_target_prob, 4),
            "original_image_b64": _pil_to_base64(original_image),
            "ordering_strategy": self.config.ordering,
            "counterfactuals": [],
            "edit_steps": [],
            "candidate_attempts": [],
        }
        if transform_info is not None:
            base_payload["preprocessing_applied"] = transform_info

        if actual_idx == target_idx:
            return {
                **base_payload,
                "counterfactual_status": "already_target",
                "conceptual_edits": {
                    "substitutions": [],
                    "additions": [],
                    "addition_details": [],
                    "removals": [],
                    "removal_details": [],
                    "preserved": [],
                    "transf": [],
                    "added_objs": [],
                    "removed_objs": [],
                    "total_cost": 0.0,
                },
                "note": "The image is already classified as the requested target label.",
            }

        # ------------------------------------------------------------------
        # Stage 1: Concept extraction & Reference retrieval (Section 3.1)
        # ------------------------------------------------------------------
        try:
            ref_data = (
                reference_dataset
                if reference_dataset is not None
                else load_reference_dataset(self.config.reference_dataset_path)
            )
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            return {
                **base_payload,
                "error": (
                    f"Could not read the V-CECE reference dataset "
                    f"'{self.config.reference_dataset_path}': {exc}"
                ),
                "counterfactual_status": "concept_error",
            }
        matched_reference: dict[str, Any] | None = None
        visually_grounded = False
        grounding_note: str | None = None

        try:
            if self.config.variant in ("v_cece", "v_cece_repro"):
                if not source_concepts:
                    raise VCECEConceptError(
                        f"'{self.config.variant}' requires annotated source_concepts for the query "
                        "image (or use variant='v_cece_vlm' for reference-free VLM extraction)."
                    )
                src_list = list(source_concepts)
                if self.config.variant == "v_cece_repro" and not ref_data:
                    raise VCECEConceptError(
                        "Strict 'v_cece_repro' mode requires an annotated reference_dataset "
                        "for target-class reference image retrieval."
                    )
                if target_concepts and self.config.variant != "v_cece_repro":
                    tgt_list = list(target_concepts)
                    conceptual_plan = find_conceptual_edits(
                        src_list, tgt_list, distance_metric=self.config.distance_metric
                    )
                    concept_source = "annotated_concepts"
                elif ref_data:
                    matched_reference, conceptual_plan = retrieve_closest_reference(
                        src_list,
                        ref_data,
                        target_label=labels[target_idx],
                        distance_metric=self.config.distance_metric,
                    )
                    tgt_list = list(matched_reference["concepts"])
                    concept_source = "reference_dataset_retrieval"
                else:
                    raise VCECEConceptError(
                        "Faithful 'v_cece' mode requires a reference_dataset (or explicit "
                        "target_concepts) to retrieve the closest target-class reference image."
                    )
            else:
                # v_cece_vlm or v_cece_attribution
                if source_concepts and (target_concepts or ref_data):
                    src_list = list(source_concepts)
                    if target_concepts:
                        tgt_list = list(target_concepts)
                        conceptual_plan = find_conceptual_edits(
                            src_list, tgt_list, distance_metric=self.config.distance_metric
                        )
                        concept_source = "annotated_concepts"
                    else:
                        matched_reference, conceptual_plan = retrieve_closest_reference(
                            src_list,
                            ref_data,
                            target_label=labels[target_idx],
                            distance_metric=self.config.distance_metric,
                        )
                        tgt_list = list(matched_reference["concepts"])
                        concept_source = "reference_dataset_retrieval"
                else:
                    vlm_src, vlm_tgt = extract_concepts_via_vlm(
                        original_image,
                        source_label=actual_label,
                        target_label=labels[target_idx],
                        vlm_fn=self._effective_vlm_fn(),
                        max_retries=self.config.vlm_max_retries,
                    )
                    src_list = list(source_concepts) if source_concepts else vlm_src
                    if not source_concepts and self._vlm_fn is None:
                        from src.agent.thread_context import is_known_text_only_model

                        if (not self.config.vlm_model.strip()) and is_known_text_only_model():
                            # A text-only LLM proposed these concepts without seeing the
                            # image. Keep them only as unverified unless GroundingDINO
                            # actually detects them.
                            grounding_note = (
                                "Source concepts were proposed by a text-only LLM and were not "
                                "checked against the image."
                            )
                            try:
                                maybe_editor = self._resolve_editor()
                            except VCECEGeneratorError:
                                maybe_editor = None
                            if maybe_editor is not None and hasattr(
                                maybe_editor, "detect_visible_concepts"
                            ):
                                try:
                                    grounded = maybe_editor.detect_visible_concepts(
                                        original_image, src_list
                                    )
                                except Exception as exc:
                                    grounded = []
                                    grounding_note = (
                                        "Source concepts were proposed by a text-only LLM; the "
                                        f"GroundingDINO check failed ({exc}), so they are "
                                        "unverified."
                                    )
                                else:
                                    if not grounded:
                                        grounding_note = (
                                            "Source concepts were proposed by a text-only LLM; "
                                            "GroundingDINO detected none of them, so they are "
                                            "unverified."
                                        )
                                if grounded:
                                    src_list = grounded
                                    visually_grounded = True
                                    grounding_note = None
                    if target_concepts:
                        tgt_list = list(target_concepts)
                        conceptual_plan = find_conceptual_edits(
                            src_list, tgt_list, distance_metric=self.config.distance_metric
                        )
                        concept_source = "vlm_and_target_annotations"
                    elif ref_data:
                        matched_reference, conceptual_plan = retrieve_closest_reference(
                            src_list,
                            ref_data,
                            target_label=labels[target_idx],
                            distance_metric=self.config.distance_metric,
                        )
                        tgt_list = list(matched_reference["concepts"])
                        concept_source = "vlm_source_with_reference_retrieval"
                    else:
                        tgt_list = vlm_tgt
                        conceptual_plan = find_conceptual_edits(
                            src_list, tgt_list, distance_metric=self.config.distance_metric
                        )
                        concept_source = "llm_grounding_dino" if visually_grounded else "vlm"
        except VCECEError as exc:
            return {
                **base_payload,
                "error": str(exc),
                "counterfactual_status": "concept_error",
            }

        conceptual_plan["source_concepts"] = src_list
        conceptual_plan["target_concepts"] = tgt_list
        conceptual_plan["concept_extraction_source"] = concept_source
        conceptual_plan["visually_grounded"] = visually_grounded
        if grounding_note:
            conceptual_plan["grounding_note"] = grounding_note
        if matched_reference is not None:
            conceptual_plan["reference_image_id"] = matched_reference.get("image_id")

        if (
            not conceptual_plan["substitutions"]
            and not conceptual_plan["additions"]
            and not conceptual_plan["removals"]
        ):
            return {
                **base_payload,
                "counterfactual_status": "no_conceptual_edits",
                "conceptual_edits": conceptual_plan,
                "note": "Source and target concept sets have zero semantic edit distance.",
            }

        try:
            empirical_global = (
                global_importance
                if global_importance is not None
                else (
                    compute_global_concept_importance(
                        ref_data,
                        source_label=actual_label,
                        target_label=labels[target_idx],
                        normalize=self.config.normalize_global_importance,
                        distance_metric=self.config.distance_metric,
                    )
                    if ref_data
                    else {}
                )
            )
        except VCECEError as exc:
            return {
                **base_payload,
                "error": f"Global concept importance failed on the reference dataset: {exc}",
                "counterfactual_status": "concept_error",
                "conceptual_edits": conceptual_plan,
            }
        conceptual_plan["global_importance"] = empirical_global

        if self.config.ordering == "global" and not empirical_global:
            return {
                **base_payload,
                "error": (
                    "Global ordering needs empirical concept importance from an annotated "
                    f"reference dataset with both '{actual_label}' and '{labels[target_idx]}' "
                    "instances, and none is available. Use ordering 'global_local' or 'local', "
                    "or configure VCECE_REFERENCE_DATASET_PATH."
                ),
                "counterfactual_status": "concept_error",
                "conceptual_edits": conceptual_plan,
            }

        # ------------------------------------------------------------------
        # Stage 2: Generative Editing & Black-Box Verification Loop
        # ------------------------------------------------------------------
        try:
            editor = self._resolve_editor()
        except VCECEGeneratorError as exc:
            planned = order_conceptual_edits(
                conceptual_plan,
                source_label=actual_label,
                target_label=labels[target_idx],
                ordering=self.config.ordering,
                global_importance=empirical_global,
                max_steps=self.config.max_steps,
            )
            return {
                **base_payload,
                "error": str(exc),
                "counterfactual_status": "generator_unavailable",
                "conceptual_edits": conceptual_plan,
                "planned_edits": planned,
            }

        def score_pil(pil_image: Image.Image) -> tuple[int, np.ndarray]:
            t_in = self._preprocess_pil_for_model(
                pil_image,
                reference_tensor=tensor,
                preprocessing=preprocessing,
                prepare_fn=prepare_pil_image_with_info,
            )
            with torch.no_grad():
                out = model(t_in)
                if out.dim() == 1:
                    out = out.unsqueeze(0)
                p = torch.softmax(out.float(), dim=1)[0].detach().cpu().numpy()
            return int(np.argmax(p)), p

        def compute_attribution_mask(pil_image: Image.Image) -> Image.Image | None:
            if self.config.variant != "v_cece_attribution":
                return None
            t_in, mask_transform = self._preprocess_pil_for_model(
                pil_image,
                reference_tensor=tensor,
                preprocessing=preprocessing,
                prepare_fn=prepare_pil_image_with_info,
                return_info=True,
            )
            gefa_res = image_explainer._compute_gefa_heatmap(
                model,
                t_in,
                target_class=actual_idx,
                contrast_class=target_idx,
                score_mode="contrast_source_minus_target",
                sample_num=256,
            )
            if not gefa_res or "heatmap" not in gefa_res:
                return None
            hm = np.asarray(gefa_res["heatmap"], dtype=np.float32)
            hm = hm - float(hm.min())
            if float(hm.max()) > 0:
                hm = hm / float(hm.max())
            # The heatmap is in letterboxed model-input coordinates: drop the padding and
            # map the content area back onto this image's own pixels.
            hm = project_heatmap_to_original(hm, mask_transform.to_dict())
            thresh = float(np.quantile(hm, 0.70))
            binary = (hm >= thresh).astype(np.uint8) * 255
            mask = Image.fromarray(binary, mode="L")
            if mask.size != pil_image.size:
                mask = mask.resize(pil_image.size, Image.Resampling.BILINEAR)
            return mask

        current_image = original_image
        current_objects = list(src_list)
        prev_target_prob = orig_target_prob
        edit_steps: list[dict[str, Any]] = []
        verified_counterfactuals: list[dict[str, Any]] = []
        vlm_fallback_steps: list[int] = []

        try:
            if self.config.ordering == "local":
                remaining_added = list(conceptual_plan["added_objs"])
                remaining_removed = list(conceptual_plan["removed_objs"])
                step_limit = (
                    self.config.max_steps
                    if (self.config.max_steps is not None and self.config.max_steps > 0)
                    else (len(remaining_added) + len(remaining_removed))
                )
                step_num = 0
                while (remaining_added or remaining_removed) and step_num < step_limit:
                    action, arg1, arg2 = vlm_select_local_step(
                        current_image,
                        current_objects=current_objects,
                        added_objects=remaining_added,
                        removed_objects=remaining_removed,
                        vlm_fn=self._effective_vlm_fn(),
                        max_retries=self.config.vlm_max_retries,
                    )
                    if action == "add":
                        detection_prompt = arg2
                        positive_prompt = arg1
                        src_concept, tgt_concept = arg2, arg1
                        verified_concept = arg1
                        description = f"Add '{arg1}' at '{arg2}'"
                        if arg1 in remaining_added:
                            remaining_added.remove(arg1)
                        elif remaining_added:
                            remaining_added.pop(0)
                    elif action == "remove":
                        detection_prompt = arg1
                        positive_prompt = arg2
                        src_concept, tgt_concept = arg1, arg2
                        verified_concept = arg1
                        description = f"Remove '{arg1}' (replace with '{arg2}')"
                        if arg1 in remaining_removed:
                            remaining_removed.remove(arg1)
                        elif remaining_removed:
                            remaining_removed.pop(0)
                    else:
                        detection_prompt = arg1
                        positive_prompt = arg2
                        src_concept, tgt_concept = arg1, arg2
                        verified_concept = arg2
                        description = f"Replace '{arg1}' with '{arg2}'"
                        if arg2 in remaining_added:
                            remaining_added.remove(arg2)
                        elif remaining_added:
                            remaining_added.pop(0)
                        if arg1 in remaining_removed:
                            remaining_removed.remove(arg1)
                        elif remaining_removed:
                            remaining_removed.pop(0)

                    attr_mask = compute_attribution_mask(current_image)
                    edited_img, mask_pil = self._invoke_editor(
                        editor, current_image, detection_prompt, positive_prompt, attr_mask
                    )
                    visual_ok = self._verify_visual_edit(edited_img, action, verified_concept)
                    if visual_ok:
                        if action in ("remove", "replace") and arg1 in current_objects:
                            current_objects.remove(arg1)
                        if action == "add":
                            current_objects.append(arg1)
                        elif action == "replace":
                            current_objects.append(arg2)

                    step_num += 1
                    current_image = edited_img
                    pred_idx, step_probs = score_pil(current_image)
                    target_prob = float(step_probs[target_idx])
                    step_gain = target_prob - prev_target_prob
                    cum_gain = target_prob - orig_target_prob
                    prev_target_prob = target_prob
                    flipped = pred_idx == target_idx

                    edit_steps.append(
                        {
                            "step": step_num,
                            "action": action,
                            "source_concept": src_concept,
                            "target_concept": tgt_concept,
                            "detection_prompt": detection_prompt,
                            "positive_prompt": positive_prompt,
                            "description": description,
                            "visual_edit_verified": bool(visual_ok),
                            "predicted_label": labels[pred_idx],
                            "target_probability": round(target_prob, 4),
                            "original_class_probability": round(float(step_probs[actual_idx]), 4),
                            "step_confidence_gain": round(step_gain, 4),
                            "cumulative_confidence_gain": round(cum_gain, 4),
                            "confidence_gain": round(step_gain, 4),
                            "flipped": bool(flipped),
                            "image_b64": _pil_to_base64(edited_img),
                            "mask_b64": _pil_to_base64(mask_pil),
                        }
                    )
                    if flipped:
                        break
            else:
                ordered_steps = order_conceptual_edits(
                    conceptual_plan,
                    source_label=actual_label,
                    target_label=labels[target_idx],
                    ordering=self.config.ordering,
                    global_importance=empirical_global,
                    max_steps=self.config.max_steps,
                )
                added_set = set(conceptual_plan["added_objs"])
                removed_set = set(conceptual_plan["removed_objs"])
                step_num = 0

                for step_spec in ordered_steps:
                    action = step_spec["action"]
                    objects_before_step = list(current_objects)
                    used_vlm_fallback = False
                    if action == "remove":
                        obj = step_spec["source_concept"]
                        if obj in added_set or obj not in current_objects:
                            continue
                        background, used_vlm_fallback = self._query_vlm_context(
                            prompt_remove_object(obj),
                            current_image,
                            fallback="natural background",
                        )
                        detection_prompt = obj
                        positive_prompt = background
                        src_concept, tgt_concept = obj, background
                        description = f"Remove '{obj}' (fill with '{background}')"
                        verified_concept = obj
                        current_objects.remove(obj)
                    elif action == "add":
                        obj = step_spec["target_concept"]
                        if obj in removed_set or obj in current_objects:
                            continue
                        add_prompt = prompt_add_object(obj)
                        if concept_source == "llm_grounding_dino" and current_objects:
                            add_prompt = (
                                f"Detected visible objects in the image: {current_objects}. "
                                f"Pick the single object from that list to replace in order to "
                                f"naturally introduce '{obj}'. Return ONLY that exact object name."
                            )
                        add_region, used_vlm_fallback = self._query_vlm_context(
                            add_prompt,
                            current_image,
                            fallback=current_objects[0]
                            if current_objects
                            else actual_label.lower(),
                        )
                        if (
                            concept_source == "llm_grounding_dino"
                            and current_objects
                            and add_region.lower() not in [c.lower() for c in current_objects]
                        ):
                            add_region = current_objects[0]
                        detection_prompt = add_region
                        positive_prompt = obj
                        src_concept, tgt_concept = add_region, obj
                        description = f"Add '{obj}' (at '{add_region}')"
                        verified_concept = obj
                        current_objects.append(obj)
                    else:
                        src_concept = step_spec["source_concept"]
                        tgt_concept = step_spec["target_concept"]
                        detection_prompt = src_concept
                        positive_prompt = tgt_concept
                        description = f"Replace '{src_concept}' with '{tgt_concept}'"
                        verified_concept = tgt_concept
                        if src_concept in current_objects:
                            current_objects.remove(src_concept)
                        current_objects.append(tgt_concept)

                    attr_mask = compute_attribution_mask(current_image)
                    edited_img, mask_pil = self._invoke_editor(
                        editor, current_image, detection_prompt, positive_prompt, attr_mask
                    )
                    visual_ok = self._verify_visual_edit(edited_img, action, verified_concept)
                    if not visual_ok:
                        current_objects = objects_before_step
                    if used_vlm_fallback:
                        vlm_fallback_steps.append(step_num + 1)
                    step_num += 1
                    current_image = edited_img
                    pred_idx, step_probs = score_pil(current_image)
                    target_prob = float(step_probs[target_idx])
                    step_gain = target_prob - prev_target_prob
                    cum_gain = target_prob - orig_target_prob
                    prev_target_prob = target_prob
                    flipped = pred_idx == target_idx

                    edit_steps.append(
                        {
                            "step": step_num,
                            "action": action,
                            "source_concept": src_concept,
                            "target_concept": tgt_concept,
                            "detection_prompt": detection_prompt,
                            "positive_prompt": positive_prompt,
                            "description": description,
                            "semantic_cost": step_spec.get("cost", 0.0),
                            "global_importance": step_spec.get("importance", 0.0),
                            "visual_edit_verified": bool(visual_ok),
                            "vlm_context_fallback": used_vlm_fallback,
                            "predicted_label": labels[pred_idx],
                            "target_probability": round(target_prob, 4),
                            "original_class_probability": round(float(step_probs[actual_idx]), 4),
                            "step_confidence_gain": round(step_gain, 4),
                            "cumulative_confidence_gain": round(cum_gain, 4),
                            "confidence_gain": round(step_gain, 4),
                            "flipped": bool(flipped),
                            "image_b64": _pil_to_base64(edited_img),
                            "mask_b64": _pil_to_base64(mask_pil),
                        }
                    )
                    if flipped:
                        break
        except VCECEError as exc:
            return {
                **base_payload,
                "error": str(exc),
                "counterfactual_status": "editor_error",
                "conceptual_edits": conceptual_plan,
                "edit_steps": edit_steps,
            }

        if edit_steps and edit_steps[-1]["flipped"]:
            final = edit_steps[-1]
            # Map each executed step to its own individual step_confidence_gain (Delta_t)
            per_step_changes = {
                f"step_{s['step']}_{s['action']}": {
                    "original": str(s["source_concept"]),
                    "counterfactual": str(s["target_concept"]),
                    "difference": s["step_confidence_gain"],
                    "cumulative_difference": s["cumulative_confidence_gain"],
                }
                for s in edit_steps
            }
            verified_counterfactuals.append(
                {
                    "step": final["step"],
                    "predicted_label": final["predicted_label"],
                    "target_probability": final["target_probability"],
                    "step_confidence_gain": final["step_confidence_gain"],
                    "cumulative_confidence_gain": final["cumulative_confidence_gain"],
                    "confidence_gain": final["cumulative_confidence_gain"],
                    "action": final["action"],
                    "source_concept": final["source_concept"],
                    "target_concept": final["target_concept"],
                    "description": final["description"],
                    "applied_edits": [s["description"] for s in edit_steps],
                    "image_b64": final["image_b64"],
                    "mask_b64": final["mask_b64"],
                    "feature_changes": per_step_changes,
                }
            )

        attempts = (
            [
                {
                    "step": s["step"],
                    "description": s["description"],
                    "predicted_label": s["predicted_label"],
                    "target_probability": s["target_probability"],
                    "step_confidence_gain": s["step_confidence_gain"],
                    "cumulative_confidence_gain": s["cumulative_confidence_gain"],
                    "status": "rejected",
                    "rejection_reasons": ["target_label_not_reached"],
                }
                for s in edit_steps
            ]
            if not verified_counterfactuals
            else []
        )

        return {
            **base_payload,
            "counterfactual_status": (
                "candidates_found" if verified_counterfactuals else "no_candidate_found"
            ),
            "conceptual_edits": conceptual_plan,
            "edit_steps": edit_steps,
            "counterfactuals": verified_counterfactuals,
            "candidate_attempts": attempts,
            **(
                {
                    "warnings": [
                        "The VLM context query failed at step(s) "
                        f"{vlm_fallback_steps}; a default edit prompt was used instead."
                    ]
                }
                if vlm_fallback_steps
                else {}
            ),
            "note": (
                f"{self.config.variant} flipped the prediction from '{actual_label}' to "
                f"'{labels[target_idx]}' in {len(edit_steps)} conceptual edit step(s)."
                if verified_counterfactuals
                else (
                    f"{self.config.variant} executed {len(edit_steps)} conceptual edit step(s), "
                    f"but the classifier prediction remained '{edit_steps[-1]['predicted_label']}'."
                    if edit_steps
                    else "No applicable conceptual edits were executed."
                )
            ),
        }

    @staticmethod
    def _invoke_editor(
        editor: Any,
        image: Image.Image,
        detection_prompt: str,
        positive_prompt: str,
        attribution_mask: Image.Image | None,
    ) -> tuple[Image.Image, Image.Image]:
        if hasattr(editor, "edit"):
            return editor.edit(
                image,
                detection_prompt=detection_prompt,
                positive_prompt=positive_prompt,
                attribution_mask=attribution_mask,
            )
        if callable(editor):
            return editor(image, detection_prompt, positive_prompt, attribution_mask)
        raise VCECEGeneratorError(f"Invalid V-CECE editor object: {editor!r}")

    @staticmethod
    def _preprocess_pil_for_model(
        image: Image.Image,
        reference_tensor: Any,
        preprocessing: dict[str, Any] | None,
        prepare_fn: Callable[..., tuple[Any, Any]],
        return_info: bool = False,
    ) -> Any:
        """Reuse the classifier's canonical preprocessing contract from instance_store.

        With ``return_info=True`` returns ``(tensor, transform_info)`` so model-space maps can be
        projected back onto the image.
        """
        device = reference_tensor.device
        dtype = reference_tensor.dtype

        if preprocessing and isinstance(preprocessing.get("size"), (list, tuple)):
            tensor, info = prepare_fn(image, preprocessing=preprocessing)
            tensor = tensor.to(device=device, dtype=dtype)
            return (tensor, info) if return_info else tensor

        _, channels, height, width = reference_tensor.shape
        synthesized_contract = {
            **(preprocessing or {}),
            "size": [int(height), int(width)],
            "color_mode": (preprocessing or {}).get(
                "color_mode", "grayscale" if channels == 1 else "rgb"
            ),
            "resize_mode": (preprocessing or {}).get("resize_mode", "letterbox"),
        }
        tensor, info = prepare_fn(image, preprocessing=synthesized_contract)
        tensor = tensor.to(device=device, dtype=dtype)
        return (tensor, info) if return_info else tensor
