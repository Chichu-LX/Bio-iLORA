"""Dataset utilities for Step 7 smoke and training runs."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info


SOURCE_MAP = {
    "bindingdb": 0,
    "pdbbind": 1,
    "csar": 1,
    "csar_nrc_hiq": 1,
    "davis": 2,
    "kiba": 3,
    "yamanishi_08": 4,
    "yamanishi08": 4,
    "unknown": 7,
}
AFFINITY_TYPE_MAP = {
    "unified_pAffinity_or_zero": 0,
    "unified_pAffinity_or_kiba_or_zero": 1,
    "csar_neg_log10_k": 2,
    "dti_binary_no_affinity": 3,
    "unknown": 7,
}
AFFINITY_RULE_MAP = {
    "pAffinity_median": 0,
    "dti_negative_forced_zero": 1,
    "pdbbind_positive_pAffinity": 2,
    "Kd_nM_to_pAffinity": 3,
    "kiba_positive_score": 4,
    "unknown": 5,
    "dti_binary_no_affinity": 6,
    "kiba_measured_score": 7,
    "csar_neg_log10_k": 8,
}
NO_DTA_SUPERVISION_RULES = {
    "dti_negative_forced_zero",
    "dti_binary_no_affinity",
}
MEASURED_DTA_SUPERVISION_RULES = {
    "pAffinity_median",
    "pdbbind_positive_pAffinity",
    "Kd_nM_to_pAffinity",
    "kiba_positive_score",
    "kiba_measured_score",
    "csar_neg_log10_k",
}
FORCED_ZERO_AFFINITY_RULE_ID = AFFINITY_RULE_MAP["dti_negative_forced_zero"]
PAIR_GRAPH_SCHEMA_VERSION = 2


def source_id(name: str) -> int:
    return SOURCE_MAP.get(str(name).lower(), SOURCE_MAP["unknown"])


def affinity_type_id(name: str) -> int:
    return AFFINITY_TYPE_MAP.get(str(name), AFFINITY_TYPE_MAP["unknown"])


def affinity_rule_id(name: str) -> int:
    return AFFINITY_RULE_MAP.get(str(name), AFFINITY_RULE_MAP["unknown"])


def resolve_affinity_rule(row: Dict, dti_label: float, raw_affinity: float) -> str:
    """Return the explicit label-construction rule used by the paper schema.

    Older pair-graph shards may not contain ``affinity_rule``. Those rows are
    mapped deterministically from auditable source/label fields instead of being
    silently assigned rule 0 (``pAffinity_median``).
    """

    for key in ("affinity_rule", "label_construction_rule", "affinity_label_rule"):
        value = str(row.get(key, "") or "").strip()
        if value:
            return value
    source = str(row.get("source", "") or "").lower()
    affinity_type = str(row.get("affinity_type", "") or "")
    if affinity_type == "dti_binary_no_affinity":
        return "dti_binary_no_affinity"
    if dti_label < 0.5 and raw_affinity == 0.0:
        return "dti_negative_forced_zero"
    if source in {"csar", "csar_nrc_hiq"}:
        return "csar_neg_log10_k"
    if source == "pdbbind":
        return "pdbbind_positive_pAffinity"
    if source == "kiba":
        return "kiba_positive_score"
    if "kd" in affinity_type.lower() and "nm" in affinity_type.lower():
        return "Kd_nM_to_pAffinity"
    if raw_affinity != 0.0:
        return "pAffinity_median"
    return "unknown"


def stable_hash_int(text: str, modulo: int = 1_000_003) -> int:
    digest = hashlib.md5(str(text).encode("utf-8")).hexdigest()
    return int(digest, 16) % modulo


def stable_hash_vector(text: str, dim: int = 32) -> List[float]:
    """Deterministic frozen feature vector used as an offline encoder cache slot.

    The vector is intentionally computed outside the model and has no trainable
    state. In the second-version pipeline this field can be replaced by cached
    ESM-2/ChemBERTa/Uni-Mol embeddings without changing the model interface.
    """
    seed = stable_hash_int(text, 2**31 - 1)
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(dim)]


class FrozenFeatureLookup:
    """Lookup cached encoder embeddings and project them to the prefix size.

    Expected npz schemas:
    - ligand/ChemBERTa: ``drug_ids`` + ``embeddings``
    - protein/ESM: ``target_ids`` + ``embeddings``

    Missing IDs are reported to the caller, which either fails or uses an
    explicitly enabled deterministic hash fallback.
    """

    def __init__(self, npz_path: str | Path | None, id_key: str, output_dim: int = 32, seed: int = 20260620) -> None:
        self.path = Path(npz_path) if npz_path else None
        self.id_key = id_key
        self.output_dim = output_dim
        self.ids: dict[str, int] = {}
        self.embeddings = None
        if not self.path:
            return
        if not self.path.exists():
            raise FileNotFoundError(f"frozen embedding npz not found: {self.path}")
        import numpy as np

        with np.load(self.path, allow_pickle=True) as data:
            if id_key not in data or "embeddings" not in data:
                raise KeyError(f"{self.path} must contain '{id_key}' and 'embeddings'")
            ids = data[id_key]
            if ids.ndim != 1 or not ids.size:
                raise ValueError(f"{self.path}: expected a nonempty 1-D ID array")
            raw_ids = [str(x) for x in ids.tolist()]
            raw_emb = data["embeddings"].astype("float32", copy=False)
        if raw_emb.ndim != 2 or not raw_emb.shape[1]:
            raise ValueError(f"embeddings in {self.path} must be 2D, got {raw_emb.shape}")
        if len(raw_ids) != raw_emb.shape[0]:
            raise ValueError(
                f"{self.path}: {len(raw_ids)} ids do not match "
                f"{raw_emb.shape[0]} embedding rows"
            )
        if len(set(raw_ids)) != len(raw_ids):
            raise ValueError(f"{self.path}: duplicate ids are not allowed")
        if not np.isfinite(raw_emb).all():
            raise ValueError(f"{self.path}: embeddings contain non-finite values")
        self.ids = {item_id: i for i, item_id in enumerate(raw_ids)}
        self.embeddings = self._project(raw_emb, output_dim, seed)

    @staticmethod
    def _project(raw_emb, output_dim: int, seed: int):
        import numpy as np

        if raw_emb.shape[1] == output_dim:
            out = raw_emb.astype("float32", copy=False)
        else:
            rng = np.random.default_rng(seed + raw_emb.shape[1] * 17 + output_dim)
            proj = rng.normal(0.0, 1.0 / math.sqrt(max(raw_emb.shape[1], 1)), size=(raw_emb.shape[1], output_dim)).astype("float32")
            chunks = []
            for start in range(0, raw_emb.shape[0], 8192):
                chunks.append(raw_emb[start : start + 8192].astype("float32", copy=False) @ proj)
            out = np.vstack(chunks).astype("float32", copy=False) if chunks else np.zeros((0, output_dim), dtype="float32")
        mean = out.mean(axis=1, keepdims=True)
        std = out.std(axis=1, keepdims=True)
        return (out - mean) / np.clip(std, 1e-6, None)

    def get(self, item_id: str) -> List[float] | None:
        if self.embeddings is None:
            return None
        idx = self.ids.get(str(item_id))
        if idx is None:
            return None
        return self.embeddings[idx].astype("float32", copy=False).tolist()


class FrozenFeatureProvider:
    def __init__(
        self,
        drug_embedding_npz: str | Path | None = None,
        target_embedding_npz: str | Path | None = None,
        output_dim: int = 32,
        allow_hash_fallback: bool = True,
    ) -> None:
        self.drug = FrozenFeatureLookup(drug_embedding_npz, "drug_ids", output_dim, seed=20260621) if drug_embedding_npz else None
        self.target = FrozenFeatureLookup(target_embedding_npz, "target_ids", output_dim, seed=20260622) if target_embedding_npz else None
        self.output_dim = output_dim
        self.allow_hash_fallback = bool(allow_hash_fallback)

    def _fallback(self, entity_type: str, entity_id: str) -> List[float]:
        if not self.allow_hash_fallback:
            raise KeyError(
                f"missing {entity_type} embedding for {entity_id!r}; provide a "
                "complete cache or explicitly enable hash-prefix fallback"
            )
        return stable_hash_vector(entity_id, self.output_dim)

    def drug_features(self, drug_id: str) -> List[float]:
        if self.drug is not None:
            value = self.drug.get(drug_id)
            if value is not None:
                return value
        return self._fallback("drug", drug_id)

    def target_features(self, target_id: str) -> List[float]:
        if self.target is not None:
            value = self.target.get(target_id)
            if value is not None:
                return value
        return self._fallback("target", target_id)


def _squash_numeric(value: float) -> float:
    if not math.isfinite(float(value)):
        return 0.0
    sign = -1.0 if float(value) < 0 else 1.0
    return sign * min(math.log1p(abs(float(value))) / math.log1p(256.0), 1.0)


def _feature_from_community(comm: Dict, output_dim: int, fallback_key: str, strict: bool = False) -> List[float]:
    raw = comm.get("feature_vector") or comm.get("interaction_vector")
    if strict:
        if not isinstance(raw, list) or len(raw) < output_dim or not all(
            math.isfinite(float(x)) for x in raw[:output_dim]
        ):
            raise ValueError(f"missing, short or invalid community vector: {fallback_key}")
        return [_squash_numeric(float(x)) for x in raw[:output_dim]]
    values: List[float] = []
    if isinstance(raw, list):
        for item in raw:
            try:
                values.append(_squash_numeric(float(item)))
            except (TypeError, ValueError):
                continue
    if len(values) < output_dim:
        for key in (
            "size",
            "ring_atoms",
            "chiral_atoms",
            "halogen_atoms",
            "metal_atoms",
            "vdw_radius_mean",
            "gasteiger_charge_sum",
            "gasteiger_charge_mean",
            "mmff_charge_sum",
            "mmff_charge_mean",
        ):
            if key in comm:
                try:
                    values.append(_squash_numeric(float(comm[key])))
                except (TypeError, ValueError):
                    values.append(0.0)
        for group_key in ("pharmacophore_counts", "element_counts", "residue_counts"):
            group = comm.get(group_key)
            if not isinstance(group, dict):
                continue
            for sub_key in sorted(group):
                try:
                    values.append(_squash_numeric(float(group[sub_key])))
                except (TypeError, ValueError):
                    values.append(0.0)
                if len(values) >= output_dim:
                    break
            if len(values) >= output_dim:
                break
    if len(values) < output_dim:
        values.extend(stable_hash_vector(fallback_key, output_dim - len(values)))
    return values[:output_dim]


class CommunityFeatureProvider:
    """Join compact per-community summary features back into pair graph rows."""

    def __init__(self, summary_path: str | Path | None, output_dim: int = 8, strict: bool = False) -> None:
        self.strict = strict
        if strict and (not summary_path or output_dim <= 0):
            raise ValueError("V5 requires a community summary and positive feature dimension")
        self.path = Path(summary_path) if summary_path else None
        self.output_dim = max(int(output_dim), 0)
        self.features: dict[tuple[str, str], dict[str, List[List[float]]]] = {}
        self.pool: dict[tuple[str, str], List[List[float]]] = {}
        if not self.path or self.output_dim <= 0:
            return
        if not self.path.exists():
            raise FileNotFoundError(f"community summary file not found: {self.path}")
        opener = gzip.open if self.path.suffix == ".gz" else open
        mode = "rt" if self.path.suffix == ".gz" else "r"
        with opener(self.path, mode, encoding="utf-8") as fh:  # type: ignore[arg-type,operator]
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if strict:
                        raise
                    continue
                entity_type = str(row.get("entity_type", "")).lower()
                entity_id = str(row.get("entity_id", ""))
                if not entity_id or entity_type not in {"drug", "protein"}:
                    continue
                if strict and (entity_type, entity_id) in self.features:
                    raise ValueError(f"duplicate community summary: {entity_type}:{entity_id}")
                if "small_features" in row or "macro_features" in row:
                    if strict:
                        raise ValueError("V5 needs original community vectors, not legacy feature caches")
                    small = [list(map(float, x[: self.output_dim])) for x in (row.get("small_features") or [])]
                    macro = [list(map(float, x[: self.output_dim])) for x in (row.get("macro_features") or [])]
                else:
                    small = [
                        _feature_from_community(comm, self.output_dim, f"{entity_type}:{entity_id}:small:{i}", strict)
                        for i, comm in enumerate(row.get("small_communities") or [])
                    ]
                    macro = [
                        _feature_from_community(comm, self.output_dim, f"{entity_type}:{entity_id}:macro:{i}", strict)
                        for i, comm in enumerate(row.get("macro_communities") or [])
                    ]
                self.features[(entity_type, entity_id)] = {"small": small, "macro": macro}
                if not strict:
                    self.pool.setdefault((entity_type, "small"), []).extend(small)
                    self.pool.setdefault((entity_type, "macro"), []).extend(macro)

    def get(self, entity_type: str, entity_id: str, scale: str, idx: int) -> List[float]:
        if self.output_dim <= 0:
            return []
        bucket = self.features.get((str(entity_type).lower(), str(entity_id)), {})
        values = bucket.get(scale, [])
        if 0 <= idx < len(values):
            return values[idx]
        if self.strict:
            raise KeyError(f"missing community vector: {entity_type}:{entity_id}:{scale}:{idx}")
        return stable_hash_vector(f"{entity_type}:{entity_id}:{scale}:{idx}", self.output_dim)

    def get_mismatch(self, entity_type: str, entity_id: str, scale: str, idx: int, salt: str) -> List[float]:
        if self.output_dim <= 0:
            return []
        entity_type = str(entity_type).lower()
        candidates = self.pool.get((entity_type, scale), [])
        if not candidates:
            return self.get(entity_type, entity_id, scale, idx)
        pos = stable_hash_int(f"mismatch:{entity_type}:{entity_id}:{scale}:{idx}:{salt}", len(candidates))
        return candidates[pos]


def _load_id_set(path: str | Path | None) -> set[str] | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"pair id filter file not found: {p}")
    opener = gzip.open if p.suffix == ".gz" else open
    mode = "rt" if p.suffix == ".gz" else "r"
    ids: set[str] = set()
    with opener(p, mode, encoding="utf-8") as fh:  # type: ignore[arg-type,operator]
        for line in fh:
            val = line.strip()
            if val and not val.startswith("#"):
                ids.add(val.split(",", 1)[0])
    return ids


class SyntheticCommunityDataset(Dataset):
    def __init__(self, size: int = 256, max_tokens: int = 32, feature_dim: int = 10) -> None:
        self.size = size
        self.max_tokens = max_tokens
        self.feature_dim = feature_dim

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Dict:
        n = random.randint(8, self.max_tokens)
        tokens = torch.rand(n, self.feature_dim)
        split = random.randint(1, n - 1)
        token_side = torch.tensor(
            [0] * split + [1] * (n - split),
            dtype=torch.long,
        )
        graph_bias = torch.zeros(n, n)
        if self.feature_dim > 10:
            tokens[:, :2] = torch.nn.functional.one_hot(token_side, 2)
            tokens[:, 2:4] = torch.nn.functional.one_hot(torch.arange(n) % 2, 2)
        for _ in range(random.randint(n, n * 2)):
            i = random.randrange(split)
            j = random.randrange(split, n)
            if self.feature_dim <= 10 or tokens[i, 2] == tokens[j, 2]:
                graph_bias[i, j] = graph_bias[j, i] = random.random()
        dti = float(random.random() > 0.35)
        dta = torch.tensor(random.random() * 10 if dti else 0.0, dtype=torch.float32)
        return {
            "tokens": tokens,
            "token_side": token_side,
            "graph_bias": graph_bias,
            "drug_hash_features": torch.rand(32),
            "target_hash_features": torch.rand(32),
            "source_id": idx % 4,
            "affinity_type_id": idx % 2,
            "affinity_rule_id": 0 if dti else 1,
            "dti_label": torch.tensor(dti, dtype=torch.float32),
            "dti_weight": torch.tensor(1.0),
            "dta_label": dta,
            "dta_weight": torch.tensor(1.0 if dti else 0.0, dtype=torch.float32),
        }


class PairGraphIterableDataset(IterableDataset):
    """Stream real multi-scale pair graphs from pre-iLORA jsonl.gz shards.

    The pair graph artifact stores community counts and ligand-protein cross
    edges. This loader turns those signals into compact community tokens:

    token = [ligand, protein, small, macro, index_norm, count_norm,
             degree_sum_norm, max_edge_norm, edge_count_norm, source_norm]
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        max_samples: int = 0,
        max_small_per_side: int = 64,
        max_macro_per_side: int = 32,
        edge_scale: float = 25.0,
        repeat: bool = False,
        dta_norm_path: str | Path = "",
        graph_mode: str = "full",
        include_sources: Sequence[str] | None = None,
        exclude_sources: Sequence[str] | None = None,
        include_pair_ids_path: str | Path | None = None,
        exclude_pair_ids_path: str | Path | None = None,
        drug_embedding_npz: str | Path | None = None,
        target_embedding_npz: str | Path | None = None,
        frozen_feature_dim: int = 32,
        community_summary_path: str | Path | None = None,
        community_feature_dim: int = 0,
        strict_communities: bool = False,
        dti_only: bool = False,
        skip_invalid_rows: bool = False,
        allow_hash_prefix_fallback: bool = True,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        if not self.paths:
            raise ValueError("At least one pair-graph path is required")
        missing_paths = [str(path) for path in self.paths if not path.is_file()]
        if missing_paths:
            raise FileNotFoundError(f"Pair-graph files not found: {missing_paths}")
        if max_samples < 0:
            raise ValueError("max_samples must be non-negative")
        if max_small_per_side <= 0 or max_macro_per_side <= 0:
            raise ValueError("community caps must be positive")
        if edge_scale <= 0 or not math.isfinite(float(edge_scale)):
            raise ValueError("edge_scale must be finite and positive")
        if frozen_feature_dim <= 0:
            raise ValueError("frozen_feature_dim must be positive")
        if community_feature_dim < 0:
            raise ValueError("community_feature_dim must be non-negative")
        if repeat and max_samples:
            raise ValueError(
                "repeat=True and max_samples>0 are incompatible: a capped "
                "stream cannot provide an unbounded repeated training source"
            )
        self.max_samples = int(max_samples)
        self.max_small_per_side = int(max_small_per_side)
        self.max_macro_per_side = int(max_macro_per_side)
        self.edge_scale = float(edge_scale)
        self.repeat = repeat
        self.dta_norm = {}
        if dta_norm_path:
            norm_path = Path(dta_norm_path)
            if not norm_path.exists():
                raise FileNotFoundError(f"DTA normalization file not found: {norm_path}")
            with norm_path.open("r", encoding="utf-8") as fh:
                raw_norm = json.load(fh)
            if not isinstance(raw_norm, dict):
                raise ValueError("DTA normalization file must contain an object")
            for source, params in raw_norm.items():
                if not isinstance(params, dict):
                    raise ValueError(
                        f"DTA normalization entry for {source!r} must be an object"
                    )
                mean = float(params.get("mean", 0.0))
                std = float(params.get("std", 0.0))
                if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
                    raise ValueError(
                        f"Invalid DTA normalization for {source!r}: "
                        f"mean={mean!r}, std={std!r}"
                    )
                self.dta_norm[str(source).lower()] = {
                    "mean": mean,
                    "std": std,
                }
        self.graph_mode = graph_mode
        self.include_sources = {str(x).lower() for x in (include_sources or []) if str(x)}
        self.exclude_sources = {str(x).lower() for x in (exclude_sources or []) if str(x)}
        self.include_pair_ids = _load_id_set(include_pair_ids_path)
        self.exclude_pair_ids = _load_id_set(exclude_pair_ids_path)
        self.frozen_features = FrozenFeatureProvider(
            drug_embedding_npz,
            target_embedding_npz,
            frozen_feature_dim,
            allow_hash_fallback=allow_hash_prefix_fallback,
        )
        self.community_features = CommunityFeatureProvider(community_summary_path, community_feature_dim, strict_communities)
        self.skip_invalid_rows = bool(skip_invalid_rows)
        self.dti_only = dti_only

    def _keep_row(self, row: Dict) -> bool:
        if self.dti_only and (row.get("dti_label") in (None, "") or not float(row.get("dti_weight", 1))):
            return False
        src = str(row.get("source", "")).lower()
        pair_id = str(row.get("unified_pair_id", ""))
        if self.include_sources and src not in self.include_sources:
            return False
        if self.exclude_sources and src in self.exclude_sources:
            return False
        if self.include_pair_ids is not None and pair_id not in self.include_pair_ids:
            return False
        if self.exclude_pair_ids is not None and pair_id in self.exclude_pair_ids:
            return False
        return True

    def __iter__(self) -> Iterable[Dict]:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        shard_id = rank * num_workers + worker_id
        num_shards = max(world_size * num_workers, 1)
        local_sample_limit = 0
        if self.max_samples:
            quotient, remainder = divmod(self.max_samples, num_shards)
            local_sample_limit = quotient + int(shard_id < remainder)
            if local_sample_limit == 0:
                return
        emitted = 0
        global_idx = 0
        while True:
            initial_count = emitted
            for path in self.paths:
                with gzip.open(path, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        take = global_idx % num_shards == shard_id
                        global_idx += 1
                        if not take:
                            continue
                        if local_sample_limit and emitted >= local_sample_limit:
                            return
                        try:
                            row = json.loads(line)
                            if not self._keep_row(row):
                                continue
                            sample = pair_graph_to_sample(
                                row,
                                self.max_small_per_side,
                                self.max_macro_per_side,
                                self.edge_scale,
                                graph_mode=self.graph_mode,
                                dta_norm=self.dta_norm,
                                frozen_features=self.frozen_features,
                                community_features=self.community_features,
                            )
                        except Exception as exc:
                            if not self.skip_invalid_rows:
                                raise ValueError(
                                    f"Failed to parse pair-graph row {global_idx} from {path}"
                                ) from exc
                            continue
                        emitted += 1
                        yield sample
            if not self.repeat:
                return
            if emitted == initial_count:
                raise RuntimeError(f"no usable samples in repeating shard {shard_id}/{num_shards}")


def _norm(value: float, scale: float) -> float:
    if scale <= 0 or not math.isfinite(float(value)):
        return 0.0
    return float(max(0.0, min(value / scale, 1.0)))


def infer_dti_label(raw_label) -> float | None:
    """Missing binary evidence stays unknown, even for measured affinities."""
    if raw_label in (None, ""):
        return None
    value = float(raw_label)
    if value not in (0.0, 1.0):
        raise ValueError(f"dti_label must be binary, got {raw_label!r}")
    return value


def supervision_mask(row: Dict, name: str, available: bool) -> float:
    weight = float(row.get(name, available))
    if weight not in (0.0, 1.0) or (weight and not available):
        raise ValueError(f"Invalid {name} for available={available}: {weight!r}")
    return weight


def _validated_truncated_edges(
    edges,
    raw_ligand_count: int,
    raw_protein_count: int,
    kept_ligand_count: int,
    kept_protein_count: int,
) -> List[Dict]:
    clean: List[Dict] = []
    for edge in edges or []:
        if not isinstance(edge, dict):
            raise TypeError(f"cross edge must be an object, got {type(edge)!r}")
        li = int(edge.get("ligand_index", -1))
        pi = int(edge.get("protein_index", -1))
        weight = float(edge.get("weight", 0.0))
        if (
            li < 0
            or pi < 0
            or li >= raw_ligand_count
            or pi >= raw_protein_count
        ):
            raise ValueError(
                "cross edge index is outside the declared bipartite community "
                f"counts: ligand_index={li}, protein_index={pi}, "
                f"counts=({raw_ligand_count}, {raw_protein_count})"
            )
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"cross edge weight must be finite and nonnegative, got {weight!r}")
        if li < kept_ligand_count and pi < kept_protein_count:
            clean.append(
                {
                    "ligand_index": li,
                    "protein_index": pi,
                    "weight": weight,
                }
            )
    return clean


def _add_edge_stats(
    edges: List[Dict],
    n_lig: int,
    n_prot: int,
) -> tuple[
    List[float],
    List[float],
    List[int],
    List[int],
    List[float],
    List[float],
]:
    lig_sum = [0.0] * n_lig
    prot_sum = [0.0] * n_prot
    lig_count = [0] * n_lig
    prot_count = [0] * n_prot
    lig_max = [0.0] * n_lig
    prot_max = [0.0] * n_prot
    for edge in edges or []:
        li = int(edge.get("ligand_index", -1))
        pi = int(edge.get("protein_index", -1))
        if 0 <= li < n_lig and 0 <= pi < n_prot:
            w = float(edge.get("weight", 0.0))
            lig_sum[li] += w
            prot_sum[pi] += w
            lig_count[li] += 1
            prot_count[pi] += 1
            lig_max[li] = max(lig_max[li], w)
            prot_max[pi] = max(prot_max[pi], w)
    return lig_sum, prot_sum, lig_count, prot_count, lig_max, prot_max


def _token(
    *,
    is_ligand: bool,
    is_small: bool,
    idx: int,
    total: int,
    degree_sum: float,
    degree_count: int,
    max_edge: float,
    source_norm: float,
    edge_scale: float,
    community_features: Sequence[float] | None = None,
) -> List[float]:
    base = [
        1.0 if is_ligand else 0.0,
        0.0 if is_ligand else 1.0,
        1.0 if is_small else 0.0,
        0.0 if is_small else 1.0,
        float(idx + 1) / float(max(total, 1)),
        _norm(math.log1p(total), math.log1p(128.0)),
        _norm(math.log1p(degree_sum), math.log1p(edge_scale)),
        _norm(max_edge, edge_scale),
        _norm(degree_count, 16.0),
        source_norm,
    ]
    if community_features:
        base.extend(float(x) for x in community_features)
    return base


def _shuffle_edges(edges: List[Dict], n_lig: int, n_prot: int, seed_text: str) -> List[Dict]:
    if not edges:
        return []
    rng = random.Random(stable_hash_int(seed_text, 2**31 - 1))
    ligand_indices = [int(e.get("ligand_index", 0)) for e in edges]
    protein_indices = [int(e.get("protein_index", 0)) for e in edges]
    weights = [float(e.get("weight", 0.0)) for e in edges]
    rng.shuffle(ligand_indices)
    rng.shuffle(protein_indices)
    rng.shuffle(weights)
    return [
        {
            "ligand_index": max(0, min(n_lig - 1, ligand_indices[i])),
            "protein_index": max(0, min(n_prot - 1, protein_indices[i])),
            "weight": weights[i],
        }
        for i in range(len(edges))
    ]


def _permutation(n: int, seed_text: str) -> List[int]:
    values = list(range(n))
    if n <= 1:
        return values
    rng = random.Random(stable_hash_int(seed_text, 2**31 - 1))
    rng.shuffle(values)
    return values


def pair_graph_to_sample(
    row: Dict,
    max_small_per_side: int = 64,
    max_macro_per_side: int = 32,
    edge_scale: float = 25.0,
    dta_norm: dict | None = None,
    graph_mode: str = "full",
    frozen_features: FrozenFeatureProvider | None = None,
    community_features: CommunityFeatureProvider | None = None,
) -> Dict:
    schema_version = int(row.get("pair_graph_schema_version", 1))
    if schema_version != PAIR_GRAPH_SCHEMA_VERSION:
        raise ValueError(
            "pair graph schema is stale: "
            f"found={schema_version}, expected={PAIR_GRAPH_SCHEMA_VERSION}; "
            "rebuild unified/external pair graphs and splits with --overwrite"
        )
    dta_norm = dta_norm or {}
    n_ls_raw = int(row.get("drug_small_count") or 0)
    n_ps_raw = int(row.get("protein_small_count") or 0)
    n_lm_raw = int(row.get("drug_macro_count") or 0)
    n_pm_raw = int(row.get("protein_macro_count") or 0)
    n_ls = min(max(n_ls_raw, 1), max_small_per_side)
    n_ps = min(max(n_ps_raw, 1), max_small_per_side)
    n_lm = min(max(n_lm_raw, 1), max_macro_per_side)
    n_pm = min(max(n_pm_raw, 1), max_macro_per_side)
    small_edges = _validated_truncated_edges(
        row.get("small_cross_edges", []),
        n_ls_raw,
        n_ps_raw,
        n_ls,
        n_ps,
    )
    macro_edges = _validated_truncated_edges(
        row.get("macro_cross_edges", []),
        n_lm_raw,
        n_pm_raw,
        n_lm,
        n_pm,
    )
    if graph_mode == "small_only":
        macro_edges = []
    elif graph_mode == "macro_only":
        small_edges = []
    elif graph_mode == "no_bias":
        small_edges = []
        macro_edges = []
    elif graph_mode in {"edge_shuffle", "edge_community_mismatch"}:
        seed = str(row.get("unified_pair_id") or row.get("source_pair_id") or row.get("drug_id", ""))
        small_edges = _shuffle_edges(small_edges, n_ls, n_ps, f"{seed}:small")
        macro_edges = _shuffle_edges(macro_edges, n_lm, n_pm, f"{seed}:macro")
    elif graph_mode not in {"full", "semantic_edge_shuffle", "community_mismatch"}:
        raise ValueError(f"unknown graph_mode: {graph_mode}")
    ls_sum, ps_sum, ls_count, ps_count, ls_max, ps_max = _add_edge_stats(small_edges, n_ls, n_ps)
    lm_sum, pm_sum, lm_count, pm_count, lm_max, pm_max = _add_edge_stats(macro_edges, n_lm, n_pm)
    src = source_id(row.get("source", ""))
    src_norm = float(src) / 8.0
    drug_id = str(row.get("drug_id", ""))
    target_id = str(row.get("target_id", ""))
    community_features = community_features or CommunityFeatureProvider(None, 0)
    if community_features.strict:
        for kind, key, n_small, n_macro in [
            ("drug", drug_id, n_ls_raw, n_lm_raw), ("protein", target_id, n_ps_raw, n_pm_raw)
        ]:
            summary = community_features.features.get((kind, key), {})
            if min(n_small, n_macro) <= 0 or any(
                len(summary.get(scale, [])) != count
                for scale, count in [("small", n_small), ("macro", n_macro)]
            ):
                raise ValueError(f"missing or mismatched community counts for {kind}:{key}")
    seed = str(row.get("unified_pair_id") or row.get("source_pair_id") or row.get("drug_id", ""))
    if graph_mode == "semantic_edge_shuffle":
        ls_feature_idx = _permutation(n_ls, f"{seed}:ls_features")
        ps_feature_idx = _permutation(n_ps, f"{seed}:ps_features")
        lm_feature_idx = _permutation(n_lm, f"{seed}:lm_features")
        pm_feature_idx = _permutation(n_pm, f"{seed}:pm_features")
    else:
        ls_feature_idx = list(range(n_ls))
        ps_feature_idx = list(range(n_ps))
        lm_feature_idx = list(range(n_lm))
        pm_feature_idx = list(range(n_pm))
    mismatch_features = graph_mode in {"community_mismatch", "edge_community_mismatch"}

    def community_vector(entity_type: str, entity_id: str, scale: str, idx: int, feature_idx: int) -> List[float]:
        if mismatch_features:
            return community_features.get_mismatch(entity_type, entity_id, scale, idx, seed)
        return community_features.get(entity_type, entity_id, scale, feature_idx)

    tokens: List[List[float]] = []
    offsets = {
        "ls": 0,
        "ps": n_ls,
        "lm": n_ls + n_ps,
        "pm": n_ls + n_ps + n_lm,
    }
    for i in range(n_ls):
        tokens.append(_token(is_ligand=True, is_small=True, idx=i, total=n_ls_raw, degree_sum=ls_sum[i], degree_count=ls_count[i], max_edge=ls_max[i], source_norm=src_norm, edge_scale=edge_scale, community_features=community_vector("drug", drug_id, "small", i, ls_feature_idx[i])))
    for i in range(n_ps):
        tokens.append(_token(is_ligand=False, is_small=True, idx=i, total=n_ps_raw, degree_sum=ps_sum[i], degree_count=ps_count[i], max_edge=ps_max[i], source_norm=src_norm, edge_scale=edge_scale, community_features=community_vector("protein", target_id, "small", i, ps_feature_idx[i])))
    for i in range(n_lm):
        tokens.append(_token(is_ligand=True, is_small=False, idx=i, total=n_lm_raw, degree_sum=lm_sum[i], degree_count=lm_count[i], max_edge=lm_max[i], source_norm=src_norm, edge_scale=edge_scale, community_features=community_vector("drug", drug_id, "macro", i, lm_feature_idx[i])))
    for i in range(n_pm):
        tokens.append(_token(is_ligand=False, is_small=False, idx=i, total=n_pm_raw, degree_sum=pm_sum[i], degree_count=pm_count[i], max_edge=pm_max[i], source_norm=src_norm, edge_scale=edge_scale, community_features=community_vector("protein", target_id, "macro", i, pm_feature_idx[i])))
    n = len(tokens)
    graph_bias = torch.zeros(n, n, dtype=torch.float32)
    for edge in small_edges:
        li = offsets["ls"] + int(edge.get("ligand_index", 0))
        pi = offsets["ps"] + int(edge.get("protein_index", 0))
        w = _norm(float(edge.get("weight", 0.0)), edge_scale)
        graph_bias[li, pi] = graph_bias[pi, li] = w
    for edge in macro_edges:
        li = offsets["lm"] + int(edge.get("ligand_index", 0))
        pi = offsets["pm"] + int(edge.get("protein_index", 0))
        w = _norm(float(edge.get("weight", 0.0)), edge_scale)
        graph_bias[li, pi] = graph_bias[pi, li] = w
    raw_dta = float(row.get("affinity_label", 0.0) or 0.0)
    if not math.isfinite(raw_dta):
        raise ValueError(f"affinity_label must be finite, got {raw_dta!r}")
    label = infer_dti_label(row.get("dti_label"))
    dti = 0.0 if label is None else label
    rule_name = resolve_affinity_rule(row, dti, raw_dta)
    measured = (
        rule_name in MEASURED_DTA_SUPERVISION_RULES
        and row.get("affinity_type") != "dti_binary_no_affinity"
        and row.get("affinity_label") not in (None, "")
    )
    dta = raw_dta
    # Per-source DTA normalization (z-score)
    ns = dta_norm.get(str(row.get("source", "")).lower(), {})
    if ns:
        dta = (dta - ns.get("mean", 0.0)) / max(ns.get("std", 1.0), 1e-6)
    if frozen_features is None:
        drug_features = stable_hash_vector(drug_id, 32)
        target_features = stable_hash_vector(target_id, 32)
    else:
        drug_features = frozen_features.drug_features(drug_id)
        target_features = frozen_features.target_features(target_id)
    return {
        "unified_pair_id": row.get("unified_pair_id", ""),
        "source": row.get("source", ""),
        "affinity_type": str(row.get("affinity_type", "")),
        "affinity_rule": rule_name,
        "drug_id": drug_id,
        "target_id": target_id,
        "tokens": torch.tensor(tokens, dtype=torch.float32),
        "token_side": torch.tensor(
            [0] * n_ls + [1] * n_ps + [0] * n_lm + [1] * n_pm,
            dtype=torch.long,
        ),
        "graph_bias": graph_bias,
        "drug_hash_features": torch.tensor(drug_features, dtype=torch.float32),
        "target_hash_features": torch.tensor(target_features, dtype=torch.float32),
        "source_id": src,
        "affinity_type_id": affinity_type_id(row.get("affinity_type", "")),
        "affinity_rule_id": affinity_rule_id(rule_name),
        "dti_label": torch.tensor(dti, dtype=torch.float32),
        "dti_weight": torch.tensor(supervision_mask(row, "dti_weight", label is not None)),
        "dta_label": torch.tensor(dta, dtype=torch.float32),
        "dta_weight": torch.tensor(
            supervision_mask(row, "dta_weight", measured),
            dtype=torch.float32,
        ),
    }


def discover_pair_graph_paths(data_dir: str | Path) -> List[Path]:
    data_dir = Path(data_dir)
    if data_dir.is_file():
        return [data_dir]
    shard_dir = data_dir / "pair_shards"
    paths = sorted(shard_dir.glob("enhanced_pair_multiscale_cross_graphs.shard*.jsonl.gz"))
    if not paths:
        merged = data_dir / "enhanced_pair_multiscale_cross_graphs.jsonl.gz"
        if merged.exists():
            paths = [merged]
    if not paths:
        paths = sorted(data_dir.glob("*.jsonl.gz"))
    return paths


def collate_community_batch(samples: List[Dict]) -> Dict[str, torch.Tensor]:
    max_n = max(s["tokens"].shape[0] for s in samples)
    feat_dim = samples[0]["tokens"].shape[-1]
    b = len(samples)
    tokens = torch.zeros(b, max_n, feat_dim)
    graph_bias = torch.zeros(b, max_n, max_n)
    mask = torch.zeros(b, max_n, dtype=torch.long)
    token_side = torch.full((b, max_n), -1, dtype=torch.long)
    for i, s in enumerate(samples):
        n = s["tokens"].shape[0]
        tokens[i, :n] = s["tokens"]
        graph_bias[i, :n, :n] = s["graph_bias"]
        mask[i, :n] = 1
        token_side[i, :n] = s["token_side"]
    return {
        "tokens": tokens,
        "graph_bias": graph_bias,
        "attention_mask": mask,
        "token_side": token_side,
        "drug_hash_features": torch.stack([s["drug_hash_features"] for s in samples]),
        "target_hash_features": torch.stack([s["target_hash_features"] for s in samples]),
        "source_id": torch.tensor([s["source_id"] for s in samples], dtype=torch.long),
        "affinity_type_id": torch.tensor([s["affinity_type_id"] for s in samples], dtype=torch.long),
        "affinity_rule_id": torch.tensor([s["affinity_rule_id"] for s in samples], dtype=torch.long),
        "dti_label": torch.stack([s["dti_label"] for s in samples]),
        "dti_weight": torch.stack([s["dti_weight"] for s in samples]),
        "dta_label": torch.stack([s["dta_label"] for s in samples]),
        "dta_weight": torch.stack([s["dta_weight"] for s in samples]),
        "unified_pair_id": [str(s.get("unified_pair_id", "")) for s in samples],
        "source": [str(s.get("source", "")) for s in samples],
        "affinity_type": [str(s.get("affinity_type", "")) for s in samples],
        "affinity_rule": [str(s.get("affinity_rule", "")) for s in samples],
        "drug_id": [str(s.get("drug_id", "")) for s in samples],
        "target_id": [str(s.get("target_id", "")) for s in samples],
    }
