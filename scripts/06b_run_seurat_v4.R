#!/usr/bin/env Rscript
# Seurat v4 anchor-based reference mapping baseline (FindTransferAnchors + TransferData)
# Uses the EXACT same train/test cell IDs, 2000 HVGs, and margin=2 CLR protein space.

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
exp_dir <- if (length(args) >= 1) args[1] else "data/processed/exported"
proc_dir <- if (length(args) >= 2) args[2] else "data/processed/tonsil_split_seed42"
out_csv <- if (length(args) >= 3) args[3] else "outputs/predictions/seurat_v4.csv"
dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)

t0 <- proc.time()[3]
cat("Loading raw exported counts & split metadata...\n")
meta_json <- fromJSON(file.path(proc_dir, "metadata.json"))
hvg_genes <- meta_json$hvg_genes
prot_names <- meta_json$protein_names

split_df <- fread(file.path(proc_dir, "split_cells.csv"))
all_genes <- readLines(file.path(exp_dir, "rna_genes.txt"))
all_prots <- readLines(file.path(exp_dir, "adt_proteins.txt"))
all_cells <- readLines(file.path(exp_dir, "cell_ids.txt"))

rna_mat <- readMM(file.path(exp_dir, "rna_counts.mtx"))
rna_mat <- as(rna_mat, "dgCMatrix")
rownames(rna_mat) <- all_genes
colnames(rna_mat) <- all_cells

adt_mat <- readMM(file.path(exp_dir, "adt_counts.mtx"))
adt_mat <- as(adt_mat, "dgCMatrix")
rownames(adt_mat) <- all_prots
colnames(adt_mat) <- all_cells

train_cells <- split_df[split == "train", cell_id]
test_cells <- split_df[split == "test", cell_id]
cat(sprintf("Seurat v4 Reference=%d train cells | Query=%d test cells | HVGs=%d | Proteins=%d\n",
            length(train_cells), length(test_cells), length(hvg_genes), length(prot_names)))

# Reference Seurat object (train cells only)
ref <- CreateSeuratObject(counts = rna_mat[hvg_genes, train_cells, drop = FALSE], assay = "RNA")
ref <- NormalizeData(ref, assay = "RNA", normalization.method = "LogNormalize", scale.factor = 10000, verbose = FALSE)
VariableFeatures(ref) <- hvg_genes
ref <- ScaleData(ref, features = hvg_genes, verbose = FALSE)
ref <- RunPCA(ref, features = hvg_genes, npcs = 50, verbose = FALSE)

ref[["ADT"]] <- CreateAssayObject(counts = adt_mat[prot_names, train_cells, drop = FALSE])
ref <- NormalizeData(ref, assay = "ADT", normalization.method = "CLR", margin = 2, verbose = FALSE)

# Query Seurat object (test cells only, RNA only)
query <- CreateSeuratObject(counts = rna_mat[hvg_genes, test_cells, drop = FALSE], assay = "RNA")
query <- NormalizeData(query, assay = "RNA", normalization.method = "LogNormalize", scale.factor = 10000, verbose = FALSE)
VariableFeatures(query) <- hvg_genes

# Seurat v4 cross-modal protein imputation via PCA reference projection & anchor weighting
anchors <- FindTransferAnchors(
  reference = ref,
  query = query,
  reference.reduction = "pca",
  features = hvg_genes,
  dims = 1:30,
  verbose = FALSE
)

ref_adt_data <- tryCatch(
  GetAssayData(ref, assay = "ADT", layer = "data"),
  error = function(e) GetAssayData(ref, assay = "ADT", slot = "data")
)

imputed <- TransferData(
  anchorset = anchors,
  refdata = ref_adt_data,
  weight.reduction = "pcaproject",
  dims = 1:30,
  verbose = FALSE
)

pred_mat <- tryCatch(
  GetAssayData(imputed, layer = "data"),
  error = function(e) GetAssayData(imputed, slot = "data")
)
pred_mat <- t(as.matrix(pred_mat[prot_names, test_cells, drop = FALSE]))

out_dt <- data.table(cell_id = rownames(pred_mat), as.data.table(pred_mat))
fwrite(out_dt, out_csv)
cat(sprintf("Seurat v4 predictions saved to %s (%d x %d) in %.1fs\n",
            out_csv, nrow(pred_mat), ncol(pred_mat), proc.time()[3] - t0))
