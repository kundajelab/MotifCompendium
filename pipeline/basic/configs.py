import os
from dataclasses import dataclass, field, asdict
from typing import Union, List, Tuple


## INTERNAL -------------------------------------------------------------------------------------------------------
@dataclass
class _FilterArgs:
    # INTERNAL: Standard filter arguments
    name: str
    metric: str
    operation: str
    threshold: Union[float, bool]
    override: bool
    apply_motif: bool
    apply_cluster: bool

    def to_dict(self):
        # Return filter arguments as a dictionary
        return asdict(self)


## PARAMETERS --------------------------------------------------------------------------------------------------
@dataclass
class MetadataCols:
    # INTERNAL: Metadata columns for MotifCompendium
    label_column_prefix: str = "reference"
    filter_flag_col: str = "flag_remove"
    motif_string_col: str = "motif_string"
    sort_cluster_col: str = "sort_cluster"
    num_hits_col: str = "num_hits"
    # Input paths, per model (from the CLI)
    modisco_path_col: str = "modisco_path"
    pfm_path_col: str = "pfm_path"
    finemo_path_col: str = "finemo_path"

@dataclass
class OutputPaths:
    # Relative output paths for MotifCompendium objects and HTMLs
    mc_full: str = "motifcompendium.mc"
    mc_labeled: str = "motifcompendium_labeled.mc"
    mc_filtered: str = "motifcompendium_filtered.mc"
    mc_removed: str = "motifcompendium_removed.mc"
    mc_clustered: str = "motifcompendium_clustered.mc"

    mc_cluster: str = "motifcompendium_cluster.mc"
    mc_cluster_labeled: str = "motifcompendium_cluster_labeled.mc"
    mc_cluster_filtered: str = "motifcompendium_cluster_filtered.mc"
    mc_cluster_removed: str = "motifcompendium_cluster_removed.mc"

    mc_metacluster: str = "motifcompendium_metacluster.mc"
    mc_metacluster_labeled: str = "motifcompendium_metacluster_labeled.mc"
    mc_metacluster_filtered: str = "motifcompendium_metacluster_filtered.mc"
    mc_metacluster_removed: str = "motifcompendium_metacluster_removed.mc"

    mc_subcluster: str = "motifcompendium_subcluster.mc"
    mc_subcluster_labeled: str = "motifcompendium_subcluster_labeled.mc"
    mc_subcluster_filtered: str = "motifcompendium_subcluster_filtered.mc"
    mc_subcluster_removed: str = "motifcompendium_subcluster_removed.mc"

    html_motif_collection: str = "motifcompendium_motif_collection.html"

    html_motif_table: str = "motifcompendium_motif_table.html"
    html_motif_removed: str = "motifcompendium_motif_removed_table.html"
    html_cluster_table: str = "motifcompendium_cluster_table.html"
    html_cluster_removed: str = "motifcompendium_cluster_removed_table.html"
    html_metacluster_table: str = "motifcompendium_metacluster_table.html"
    html_metacluster_removed: str = "motifcompendium_metacluster_removed_table.html"
    html_subcluster_table: str = "motifcompendium_subcluster_table.html"
    html_subcluster_removed: str = "motifcompendium_subcluster_removed_table.html"

@dataclass
class MotifMatchArgs:
    # Parameters for matching vs. reference database
    reference_default: None = None
    # reference_default: str = os.path.join(
    #     os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    #     "pipeline",
    #     "data",
    #     "MotifCompendium-Database-Human.meme.txt",
    # )
    max_submotifs: int = 1
    min_score: float = 0.7
    base_threshold: float = 0.85
    composite_threshold: float = 0.7
    sort_threshold: float = 0.7

    save_images_motif: bool = True
    save_images_cluster: bool = True
    save_images_metacluster: bool = True
    save_images_subcluster: bool = True

@dataclass
class ClusterArgs:
    # Parameters for clustering
    algorithm: str = "cpm_leiden"
    algorithm_meta: str = "cpm_leiden"
    algorithm_sub: str = "cpm_leiden"
    algorithm_force: str = "dcc"
    algorithm_clean: str = "k_centroids"

    select_weight_col: str = "num_seqlets"
    select_scale_col: str = "motif_scale"
    scaled_weight_col: str = "scaled_weight"

    max_iter: int = 50
    seeds = [100, 200]

    aggregate_metadata: List[Tuple[str, str, str]] = field(default_factory=lambda: [
        ("name", "count", "num_motifs"),
        ("num_seqlets", "sum", "num_seqlets"),
        ("num_hits", "sum", "num_hits"),
        ("avg_dist_from_summit", "mean", "avg_dist_from_summit"),
        ("avg_contrib", "mean", "avg_contrib"),
        ("ic-scaled", "concat", "ic-scaled"),
        ("assay", "concat", "assay"),
        ("model", "concat", "model"),
        ("ID", "concat", "ID"),
        ("target", "concat", "target"),
        ("TF", "concat", "TF"),
        ("family", "concat", "family"),
        ("tissue", "concat", "tissue"),
        ("organ", "concat", "organ"),
        ("biosample", "concat", "biosample"),
        ("motifs", "concat", "motifs"),
        ("source", "concat", "source"),
    ])
    algorithm_kwargs: dict = field(default_factory=lambda: {
        "leiden": {},
        "leidenalg": {},
        "rb_leiden": {},
        "mod_leiden": {},
        "leiden_mod": {},
        "modularity_leiden": {},
        "cpm": {},
        "cpm_leiden": {},
        "leiden_cpm": {},
        "cc": {},
        "connected_components": {},
        "dcc": {"density": 1.0,},
        "dense_cc": {"density": 1.0,},
        "spectral": {"k": 100},
        "k_centroids": {},
        "k_medoids": {},
        "k_mean_distance": {},
        "k_median_distance": {},
    })

@dataclass
class VisualizeArgs:
    # Allow editable HTML table
    editable: bool = True

    # HTML table columns
    html_table_cols_base: List[str] = field(default_factory=lambda: ["name", "motif_string", "sort_cluster",
        "posneg", "num_motifs", "num_seqlets", "num_hits", "avg_dist_from_summit", "avg_contrib", "motif_scale", "ic-scaled",
        "invitro_cluster", "assay", "target", "TF", "tissue", "organ", "system", "source", "motifs", "biosample",
        "model", "ID",
    ])
    html_table_cols_label: List[str] = field(default_factory=lambda: [
        col
        for iter in range(MotifMatchArgs.max_submotifs)
            for col in [
                f"{MetadataCols.label_column_prefix}_logo{iter}",
                f"{MetadataCols.label_column_prefix}_name{iter}",
                f"{MetadataCols.label_column_prefix}_score{iter}",
            ]
        ])
    html_table_cols_quality: List[str] = field(default_factory=lambda: [
        # cluster_averages(compute_quality_stats=True): metadata columns and logos (images)
        "max_external_centroid-centroid_similarity_score",
        "max_external_centroid-centroid_similarity_cluster",
        "max_external_centroid-centroid_similarity_motif",
        "max_external_motif-motif_similarity_score",
        "max_external_motif-motif_similarity_motif2",
        "max_external_motif-motif_similarity_motif2_cluster",
        "min_internal_motif-motif_similarity_score",
        "min_internal_motif-motif_similarity_motif1",
        "min_internal_motif-motif_similarity_motif2",
    ])

    # HTML table columns per table (automatically filled in)
    html_table_cols_motif: List[str] = field(default_factory=lambda: [])
    html_table_cols_motif_removed: List[str] = field(default_factory=lambda: [])
    html_table_cols_cluster: List[str] = field(default_factory=lambda: [])
    html_table_cols_cluster_removed: List[str] = field(default_factory=lambda: [])
    html_table_cols_metacluster: List[str] = field(default_factory=lambda: [])
    html_table_cols_metacluster_removed: List[str] = field(default_factory=lambda: [])
    html_table_cols_subcluster: List[str] = field(default_factory=lambda: [])
    html_table_cols_subcluster_removed: List[str] = field(default_factory=lambda: [])

@dataclass
class MotifFilterArgs:
    # Motif metrics to be calculated
    motif_metrics: tuple = (
        'motif_entropy',
        'weighted_base_entropy',
        'weighted_position_entropy',
        'posbase_entropy_score',
        'copair_entropy_score',
        'copair_composition',
        'dinuc_entropy_score',
        'dinuc_composition',
        'dinuc_score',
        'posneg_inverted',
        'truncated',
    )
    # Motif filters to be applied
    motif_filters: tuple = (
        _FilterArgs(
            name="1_singlepeak",
            metric="motif_entropy",
            operation="<",
            threshold=0.35,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="2_noisemix",
            metric="motif_entropy",
            operation=">",
            threshold=0.75,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="3_noisypeaks",
            metric="weighted_base_entropy",
            operation=">",
            threshold=0.6,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="4_broadsingle_1",
            metric="weighted_position_entropy",
            operation=">",
            threshold=0.85,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="4_broadsingle_2",
            metric="posbase_entropy_score",
            operation=">",
            threshold=0.55,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="5_gcbias_1",
            metric="copair_entropy_score",
            operation=">",
            threshold=0.35,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="5_gcbias_2",
            metric="copair_composition",
            operation=">",
            threshold=0.45,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="6_dinucrepeat_1",
            metric="dinuc_entropy_score",
            operation=">",
            threshold=0.5,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="6_dinucrepeat_2",
            metric="dinuc_composition",
            operation=">",
            threshold=0.8,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="6_dinucrepeat_3",
            metric="dinuc_score",
            operation=">",
            threshold=0.4,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="7_minseqlets",
            metric="num_seqlets",
            operation="<",
            threshold=100,
            override=False,
            apply_motif=True,
            apply_cluster=False,
        ),
        _FilterArgs(
            name="7_minhits",
            metric=MetadataCols.num_hits_col,
            operation="<",
            threshold=100,
            override=False,
            apply_motif=True,
            apply_cluster=False,
        ),
        _FilterArgs(
            name="8_posneg_inverted",
            metric="posneg_inverted",
            operation="==",
            threshold=True,
            override=False,
            apply_motif=True,
            apply_cluster=False,
        ),
        _FilterArgs(
            name="9_truncated",
            metric="truncated",
            operation="==",
            threshold=True,
            override=False,
            apply_motif=True,
            apply_cluster=False,
        ),
    )
    # Override: filter_flag_col AND apply_filter_threshold must both be True, to keep flag True
    override_filters: tuple = (
        _FilterArgs(
            name="base_match",
            metric=f"{MetadataCols.label_column_prefix}_score0",
            operation="<",
            threshold=MotifMatchArgs.base_threshold,
            override=True,
            apply_motif=True,
            apply_cluster=True,
        ),
    ) + tuple(
        _FilterArgs(
            name="composite_match",
            metric=f"{MetadataCols.label_column_prefix}_score{iter}",
            operation="<",
            threshold=MotifMatchArgs.composite_threshold,
            override=True,
            apply_motif=True,
            apply_cluster=True,
        )
        for iter in range(1, MotifMatchArgs.max_submotifs)
    )
    # Repeat strict filters
    strict_filters: tuple = (
        _FilterArgs(
            name="2_noisemix",
            metric="motif_entropy",
            operation=">",
            threshold=0.8,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="3_noisypeaks",
            metric="weighted_base_entropy",
            operation=">",
            threshold=0.7,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="4_broadsingle_1",
            metric="weighted_position_entropy",
            operation=">",
            threshold=0.9,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="4_broadsingle_2",
            metric="posbase_entropy_score",
            operation=">",
            threshold=0.7,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="5_gcbias_1",
            metric="copair_entropy_score",
            operation=">",
            threshold=0.65,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="5_gcbias_2",
            metric="copair_composition",
            operation=">",
            threshold=0.6,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="6_dinucrepeat_1",
            metric="dinuc_entropy_score",
            operation=">",
            threshold=0.7,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="6_dinucrepeat_2",
            metric="dinuc_composition",
            operation=">",
            threshold=0.9,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="6_dinucrepeat_3",
            metric="dinuc_score",
            operation=">",
            threshold=0.45,
            override=False,
            apply_motif=True,
            apply_cluster=True,
        ),
        _FilterArgs(
            name="7_minseqlets",
            metric="num_seqlets",
            operation="<",
            threshold=20,
            override=False,
            apply_motif=True,
            apply_cluster=False,
        ),
        _FilterArgs(
            name="7_minhits",
            metric=MetadataCols.num_hits_col,
            operation="<",
            threshold=20,
            override=False,
            apply_motif=True,
            apply_cluster=False,
        ),
        _FilterArgs(
            name="9_truncated",
            metric="truncated",
            operation="==",
            threshold=True,
            override=False,
            apply_motif=True,
            apply_cluster=False,
        ),
    )

    def to_dict(self):
        # Return filters as a dictionary
        return {
            "motif_metrics": list(self.motif_metrics),
            "motif_filters": [f.to_dict() for f in self.motif_filters],
            "override_filters": [f.to_dict() for f in self.override_filters],
            "strict_filters": [f.to_dict() for f in self.strict_filters],
        }