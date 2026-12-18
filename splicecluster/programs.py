"""Requested gene sets and output keys from the completed paired GC analysis."""

DZ_MARKERS = [
    "Mki67",
    "Top2a",
    "Hmgb2",
    "Mcm2",
    "Mcm4",
    "Mcm5",
    "Mcm6",
    "Rrm2",
    "Aicda",
    "Cxcr4",
    "Bcl6",
    "Foxo1",
]

LZ_MARKERS = [
    "Rel",
    "Irf4",
    "Cd83",
    "Icam1",
    "Il21r",
    "Cd40",
    "Ccr7",
]

PLASMA_PROGRAM = [
    "Prdm1",
    "Xbp1",
    "Irf4",
    "Jchain",
    "Mzb1",
    "Derl3",
    "Ssr4",
    "Sec11c",
    "Sdc1",
    "Igha",
    "Ighm",
    "Ighg1",
    "Ighg2b",
    "Ighg2c",
    "Ighg3",
    "IGHM",
    "IGHD",
    "IGHA1",
    "IGHA2",
    "IGHG1",
    "IGHG2",
    "IGHG3",
    "IGHG4",
]

PRE_PLASMA_PROGRAM = [
    "Irf4",
    "Prdm1",
    "Xbp1",
    "Fos",
    "Jun",
    "Atf3",
    "Egr1",
    "Tnfaip3",
    "Nfkbia",
    "Bhlha15",
]

MEMORY_PROGRAM = [
    "Bach2",
    "Klf2",
    "Tcf7",
    "Hhex",
    "Il7r",
    "Ccr7",
    "Sell",
    "S1pr1",
    "Gpr183",
    "Cd27",
    "Cr2",
    "Fcrl5",
    "Tnfrsf13b",
    "Ms4a1",
    "CD27",
    "CR2",
    "FCRL5",
    "TNFRSF13B",
    "MS4A1",
]

PRE_MEMORY_PROGRAM = [
    "Bach2",
    "Klf2",
    "Ccr7",
    "Sell",
    "Gpr183",
    "S1pr1",
    "Tcf7",
    "Hhex",
]

PROGRAMS = {
    "DZLZ": {
        "display_name": "DZ–LZ",
        "programs": {
            "DZ_program": DZ_MARKERS,
            "LZ_program": LZ_MARKERS,
        },
        "axis_positive": "DZ_program",
        "axis_negative": "LZ_program",
        "rep_key": "X_delta_DZLZ_goi_t3",
        "neighbors_key": "neighbors_delta_DZLZ_t3",
        "cluster_key": "leiden_delta_DZLZ_t3",
        "umap_key": "X_umap_delta_DZLZ_t3",
        "axis_key": "compDelta_DZminusLZ_t3",
    },
    "PM": {
        "display_name": "Plasma–memory",
        "programs": {
            "Plasma_program": PLASMA_PROGRAM,
            "PrePlasma_program": PRE_PLASMA_PROGRAM,
            "Memory_program": MEMORY_PROGRAM,
            "PreMemory_program": PRE_MEMORY_PROGRAM,
        },
        "axis_positive": "Plasma_program",
        "axis_negative": "Memory_program",
        "rep_key": "X_delta_PM_goi_t3",
        "neighbors_key": "neighbors_delta_PM_t3",
        "cluster_key": "leiden_delta_PM_t3",
        "umap_key": "X_umap_delta_PM_t3",
        "axis_key": "compDelta_PlasmaMinusMemory_t3",
    },
}
