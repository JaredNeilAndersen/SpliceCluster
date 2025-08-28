Minimal SpliceCluster Workflow




# import, merge files rather than regular norm
sadata = sc.read_10x_mtx("matx_dir")

ldata = sc.read("your.loom")

adata = scv.utils.merge(sadata, ldata)

# standard pre-processing
adata.var_names_make_unique()

adata.layers["counts"] = adata.X.copy()

sc.pp.filter_cells(adata, min_genes=100)
sc.pp.filter_genes(adata, min_cells=3)

sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)

#create velocity subset
filter_high_velocity_genes(adata, top_n=2000)

# if only velocity genes are wanted
vgenes = np.asarray(adata.uns["velocity_genes"])
mask_only_vgenes = adata.var_names.isin(vgenes)
#then set  pca_gene_mask=mask_only_vgenes in compute_dynamics

# project future clustering for time t 
compute_dynamics_over_time_range(adata, t=10, replace_pca_in_adata=True,  include_velocity_genes=True)

# mask if specific t is desired 
use_velocity_time(adata, time="best")

# compute edge-wise velocity angles and reweight the graph
calculate_velocity_angles(adata, edges_only=True)                    # stores in adata.uns['velocity_edge_angles']
modify_edge_weights_by_velocity_angles_fast(adata) 

#finish analysis 
sc.tl.leiden(adata)
sc.tl.umap(adata)