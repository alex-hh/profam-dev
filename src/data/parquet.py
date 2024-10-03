from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from src.data.dataset_builders import ProteinDatasetConfig
from src.data.hf_dataset_builders import (
    HFProteinDatasetConfig,
    StreamedHFProteinDatasetBuilder,
)
from src.data.iterable_dataset_builders import (
    FileBasedIterableDatasetBuilder,
    IterableProteinDatasetConfig,
)
from src.data.objects import Protein, ProteinDocument
from src.data.preprocessing import (
    ProteinDocumentPreprocessor,
    backbone_coords_from_example,
)
from src.data.utils import random_subsample
from src.utils.tokenizers import ProFamTokenizer


def build_representative_df(
    cluster_df, has_structure: bool = False, document_id_col="fam_id"
):
    """Assumes that the document id is the accession of the representative."""
    records = []
    for _, row in cluster_df.iterrows():
        rep_index = list(row["accessions"]).index(row[document_id_col])
        rep_dict = {
            "sequence": row["sequences"][rep_index],
            "accession": row["accessions"][rep_index],
            document_id_col: row[document_id_col],
            "length": len(row["sequences"][rep_index]),
        }
        if has_structure:
            rep_dict["plddt"] = (row["plddts"][rep_index],)
            rep_dict["N"] = (row["N"][rep_index],)
            rep_dict["CA"] = (row["CA"][rep_index],)
            rep_dict["C"] = (row["C"][rep_index],)
            rep_dict["O"] = (row["O"][rep_index],)
            rep_dict["mean_plddt"] = row["plddts"][rep_index].mean()
        records.append(rep_dict)
    return pd.DataFrame(records)


def export_protein_from_cluster_df(cluster_df, cluster_id, accession):
    row = cluster_df[(cluster_df["fam_id"] == cluster_id)].iloc[0]
    rep_index = list(row["accessions"]).index(accession)
    backbone_coords, _ = backbone_coords_from_example(row)[rep_index]
    protein = Protein(
        sequence=row["sequences"][rep_index],
        accession=row["accessions"][rep_index],
        plddt=row["plddts"][rep_index],
        backbone_coords=backbone_coords,
    )
    return protein


def export_pdb_from_cluster_df(cluster_df, cluster_id, accession, filepath):
    protein = export_protein_from_cluster_df(cluster_df, cluster_id, accession)
    protein.to_pdb_file(filepath)


def uniformly_sample_clusters(
    sequences, cluster_ids, max_total_length, tokens_per_sequence=1
):
    # Step 1: Group sequences by their attributes
    clusters = defaultdict(list)
    for ix, (seq, cl_id) in enumerate(zip(sequences, cluster_ids)):
        clusters[cl_id].append((ix, seq))

    selected_ids = []
    total_length = 0

    # Step 2: Sample the same number of items from each stratum
    while True:
        unique_cluster_ids = list(clusters.keys())
        cluster = np.random.choice(unique_cluster_ids)
        candidates = clusters[cluster]
        ix, seq = candidates.pop(np.random.choice(len(candidates)))

        if (
            total_length + len(seq) + tokens_per_sequence > max_total_length
            or not clusters
        ):
            break

        selected_ids.append(ix)
        total_length += len(seq) + tokens_per_sequence

        if not candidates:
            del clusters[cluster]

    return selected_ids


def filter_on_length(
    example,
    max_tokens,
    tokenizer,
    sequence_col="sequences",
    filter_type=None,
    interleave_structure_sequence=False,
):
    if filter_type is None:
        return True
    elif filter_type == "max_seq_pos":
        return any([len(s) <= tokenizer.max_seq_pos - 1 for s in example[sequence_col]])
    elif filter_type == "max_tokens":
        # relevant for e.g. non-batched processing for if where max_tokens could be lower than max_seq_pos
        if max_tokens is None:
            return True
        elif interleave_structure_sequence:
            return (
                max([len(s) for s in example[sequence_col]])
                <= (max_tokens // 2) - tokenizer.num_start_tokens - 2
            )
        else:
            return (
                max([len(s) for s in example[sequence_col]])
                <= max_tokens - tokenizer.num_start_tokens - 1
            )
    else:
        raise ValueError(f"Unknown length filter {filter_type}")


class ParquetDatasetBuilderMixin:
    def filter_fn(
        self,
        example,
        tokenizer: ProFamTokenizer,
    ):
        super_filter = super().filter_fn(example)
        if super_filter:
            filter_num_seqs = len(example[self.cfg.sequence_col]) >= (
                self.cfg.min_sequences or 1
            )
            # TODO: we need to be very careful with this!
            filter_identifier = (
                self.cfg.holdout_identifiers is None
                or example[self.cfg.identifier_col] not in self.cfg.holdout_identifiers
            )
            length_filter = filter_on_length(
                example,
                filter_type=self.cfg.length_filter,
                max_tokens=None,
                tokenizer=tokenizer,
                sequence_col=self.cfg.sequence_col,
                interleave_structure_sequence=self.interleave_structure_sequence,
            )
            return filter_num_seqs and filter_identifier and length_filter
        return False


class ParquetSequenceBuilderMixin:
    @staticmethod
    def build_document(
        example,
        max_tokens: Optional[int] = None,
        shuffle: bool = True,
        sequence_col: str = "sequences",
        identifier_col: str = "fam_id",
        max_sequences: Optional[int] = None,
        infer_representative_from_identifier: bool = False,
    ):
        sequence_iterator = example[sequence_col]
        max_sequences_to_preprocess = (
            (max_tokens // 40) if max_sequences is None else max_sequences
        )
        # n.b. this also shuffles
        if shuffle:
            sequences = random_subsample(
                sequence_iterator,
                max_sequences_to_preprocess,
            )
        else:
            sequences = sequence_iterator[:max_sequences_to_preprocess]

        return ProteinDocument(
            sequences=sequences,
            representative_accession=example[identifier_col]
            if infer_representative_from_identifier
            else None,
            original_size=len(sequence_iterator),
            identifier=example[identifier_col],
        )

    def _build_document(
        self,
        example,
        max_tokens: Optional[int] = None,
        shuffle: bool = True,
    ):
        proteins = self.build_document(
            example,
            max_tokens=max_tokens,
            shuffle=shuffle,
            max_sequences=self.cfg.max_sequences_per_document,
            sequence_col=self.cfg.sequence_col,
            identifier_col=self.cfg.identifier_col,
            infer_representative_from_identifier=self.cfg.infer_representative_from_identifier,
        )
        proteins.identifier = self.name + "/" + proteins.identifier
        return proteins


class ParquetSequenceHFDatasetBuilder(
    ParquetSequenceBuilderMixin, StreamedHFProteinDatasetBuilder
):
    def __init__(
        self,
        name: str,
        cfg: HFProteinDatasetConfig,
        preprocessor: Optional[ProteinDocumentPreprocessor] = None,
    ):
        super().__init__(
            name=name,
            cfg=cfg,
            preprocessor=preprocessor,
            required_keys=[cfg.sequence_col],
        )


class ParquetSequenceIterableDatasetBuilder(
    ParquetSequenceBuilderMixin, FileBasedIterableDatasetBuilder
):
    def __init__(
        self,
        name: str,
        cfg: IterableProteinDatasetConfig,
        preprocessor: Optional[ProteinDocumentPreprocessor] = None,
    ):
        super().__init__(
            name=name,
            cfg=cfg,
            preprocessor=preprocessor,
            required_keys=[cfg.sequence_col],
        )


class ParquetStructureBuilderMixin:

    name: str
    cfg: ProteinDatasetConfig
    sample_uniformly_from_col: Optional[str]
    minimum_mean_plddt: Optional[float]

    @staticmethod
    def build_document(
        example,
        max_tokens: Optional[int] = None,
        shuffle: bool = True,
        max_sequences: Optional[int] = None,
        sample_uniformly_from_col: Optional[str] = None,
        structure_tokens_col: Optional[str] = None,
        sequence_col: str = "sequences",
        identifier_col: str = "fam_id",
        infer_representative_from_identifier: bool = False,
    ):
        # TODO: configure whether or not to use alignments, structure tokens col, etc.
        max_sequences_to_preprocess = (
            (max_tokens or 1e8) // 40 if max_sequences is None else max_sequences
        )
        if sample_uniformly_from_col is not None:
            assert shuffle
            sequence_ids = uniformly_sample_clusters(
                example[sequence_col],
                example[sample_uniformly_from_col],
                max_tokens - 3,
            )
        elif shuffle:
            sequence_ids = random_subsample(
                np.arange(len(example[sequence_col])),
                max_sequences_to_preprocess,
            )
        else:
            sequence_ids = np.arange(
                min(max_sequences_to_preprocess, len(example[sequence_col]))
            )
        sequences = [example[sequence_col][i] for i in sequence_ids]
        accessions = [example["accessions"][i] for i in sequence_ids]
        # we assume sequence processing and structure token processing are consistent.
        # later we will check that everything ends up the same length - which is important
        # because otherwise incorrect config could easily lead to misalignment
        if structure_tokens_col is not None:
            structure_tokens_iterator = example[structure_tokens_col]
            if structure_tokens_col == "msta_3di":
                # TODO: fix this; Hardcoded for now until we support aligning all representations
                structure_tokens = [
                    structure_tokens_iterator[i].replace("-", "").lower()
                    for i in sequence_ids
                ]
            else:
                structure_tokens = [
                    structure_tokens_iterator[i].lower() for i in sequence_ids
                ]
        else:
            # in fill missing values this gets set to mask, which in collate gets set to -100 in labels
            structure_tokens = None
        if "N" in example:
            coords, is_pdb = backbone_coords_from_example(
                example, sequence_col=sequence_col
            )
            coords = [coords[i] for i in sequence_ids]
            plddts = example["plddts"]
            plddts = [plddts[i] for i in sequence_ids]
        else:
            # TODO: support aligned coords, plddts
            coords = None
            plddts = None

        return ProteinDocument(
            sequences=sequences,
            accessions=accessions,
            plddts=plddts,
            backbone_coords=coords,
            structure_tokens=structure_tokens,
            representative_accession=example[identifier_col]
            if infer_representative_from_identifier
            else None,
            original_size=len(example["sequences"]),
            identifier=example[identifier_col],
        )

    def filter_fn(self, example):
        super_filter = super().filter_fn(example)
        if super_filter:
            if (
                self.cfg.structure_tokens_col is not None
                and example[self.cfg.structure_tokens_col] is None
            ):
                return False
            if self.minimum_mean_plddt is not None:
                mean_plddt = np.mean([np.mean(plddt) for plddt in example["plddts"]])
                filter_plddt = mean_plddt >= self.minimum_mean_plddt
                return filter_plddt
            return True
        return False

    def _build_document(
        self,
        example,
        max_tokens: Optional[int] = None,
        shuffle: bool = True,
    ):
        proteins = self.build_document(
            example,
            max_tokens=max_tokens,
            shuffle=shuffle,
            max_sequences=self.cfg.max_sequences_per_document,
            sample_uniformly_from_col=self.sample_uniformly_from_col,
            structure_tokens_col=self.cfg.structure_tokens_col,
            sequence_col=self.cfg.sequence_col,
            identifier_col=self.cfg.identifier_col,
            infer_representative_from_identifier=self.cfg.infer_representative_from_identifier,
        )
        proteins.identifier = self.name + "/" + proteins.identifier
        return proteins


class ParquetStructureHFDatasetBuilder(
    ParquetStructureBuilderMixin, StreamedHFProteinDatasetBuilder
):
    def __init__(
        self,
        name: str,
        cfg: HFProteinDatasetConfig,
        preprocessor: Optional[ProteinDocumentPreprocessor] = None,
        minimum_mean_plddt: Optional[float] = None,
        sample_uniformly_from_col: Optional[
            str
        ] = None,  # for redundancy-aware sampling
    ):
        super().__init__(
            name=name,
            cfg=cfg,
            preprocessor=preprocessor,
            required_keys=[cfg.sequence_col, cfg.structure_tokens_col]
            if cfg.structure_tokens_col is not None
            else [cfg.sequence_col],
        )
        self.sample_uniformly_from_col = sample_uniformly_from_col
        self.minimum_mean_plddt = minimum_mean_plddt


class ParquetStructureIterableDatasetBuilder(
    ParquetStructureBuilderMixin, FileBasedIterableDatasetBuilder
):
    def __init__(
        self,
        name: str,
        cfg: ProteinDatasetConfig,
        preprocessor: Optional[ProteinDocumentPreprocessor] = None,
        minimum_mean_plddt: Optional[float] = None,
        sample_uniformly_from_col: Optional[
            str
        ] = None,  # for redundancy-aware sampling
    ):
        super().__init__(
            name=name,
            cfg=cfg,
            preprocessor=preprocessor,
            required_keys=[cfg.sequence_col, cfg.structure_tokens_col]
            if cfg.structure_tokens_col is not None
            else [cfg.sequence_col],
        )
        self.minimum_mean_plddt = minimum_mean_plddt
        self.sample_uniformly_from_col = sample_uniformly_from_col
