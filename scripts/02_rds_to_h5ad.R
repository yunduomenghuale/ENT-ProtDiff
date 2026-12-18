#!/usr/bin/env Rscript
# Inspect and export Human Tonsil Atlas CITE-seq Seurat RDS object(s) cleanly for Python/R unified pipeline.

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
raw_dir <- if (length(args) >= 1) args[1] else "data/raw/extracted"
out_dir <- if (length(args) >= 2) args[2] else "data/processed/exported"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

rds_files <- list.files(raw_dir, pattern = "\\.rds$", recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
cat("Found RDS files:\n")
print(rds_files)
if (length(rds_files) == 0) {
  stop(paste("No .rds files found under", raw_dir))
}

# Pick largest RDS file if multiple exist (typically the integrated CITE-seq object)
sizes <- file.info(rds_files)$size
target_rds <- rds_files[which.max(sizes)]
cat("Loading:", target_rds, sprintf("(%.1f MB)\n", max(sizes) / 1e6))

obj <- readRDS(target_rds)
if (!inherits(obj, "Seurat")) {
  stop("Loaded RDS is not a Seurat object; class = ", paste(class(obj), collapse = ", "))
}
obj <- tryCatch(UpdateSeuratObject(obj), error = function(e) obj)

assays <- Assays(obj)
cat("Assays:", paste(assays, collapse = ", "), "\n")
cat("Total cells:", ncol(obj), "\n")
cat("Metadata columns:", paste(colnames(obj@meta.data), collapse = ", "), "\n")

# Detect RNA and ADT assays robustly
rna_assay <- if ("RNA" %in% assays) "RNA" else assays[grep("RNA", assays, ignore.case = TRUE)[1]]
adt_candidates <- assays[grep("ADT|CITE|AB|PROT", assays, ignore.case = TRUE)]
adt_assay <- if (length(adt_candidates) > 0) adt_candidates[1] else setdiff(assays, rna_assay)[1]
cat("Selected RNA assay:", rna_assay, "| ADT assay:", adt_assay, "\n")

get_counts_mat <- function(seu, assay_name) {
  # Seurat v5 LayerData or v4 GetAssayData fallback
  mat <- tryCatch(
    GetAssayData(seu, assay = assay_name, layer = "counts"),
    error = function(e) GetAssayData(seu, assay = assay_name, slot = "counts")
  )
  if (length(mat) == 0 || nrow(mat) == 0) {
    mat <- tryCatch(
      GetAssayData(seu, assay = assay_name, layer = "data"),
      error = function(e) GetAssayData(seu, assay = assay_name, slot = "data")
    )
    cat("WARNING: 'counts' empty for", assay_name, "- fell back to 'data'\n")
  }
  if (!inherits(mat, "dgCMatrix")) {
    mat <- as(mat, "dgCMatrix")
  }
  mat
}

rna_counts <- get_counts_mat(obj, rna_assay)
adt_counts <- get_counts_mat(obj, adt_assay)

# Ensure exact same cell ordering
common_cells <- intersect(colnames(rna_counts), colnames(adt_counts))
cat("Common paired RNA+ADT cells:", length(common_cells), "\n")
rna_counts <- rna_counts[, common_cells, drop = FALSE]
adt_counts <- adt_counts[, common_cells, drop = FALSE]
meta <- obj@meta.data[common_cells, , drop = FALSE]
meta$cell_id <- common_cells

# Also compute Seurat native margin=2 CLR on first 100 cells using a clean Seurat object
adt_sub100 <- adt_counts[, seq_len(min(100, ncol(adt_counts))), drop = FALSE]
seu_chk <- CreateSeuratObject(counts = adt_sub100, assay = "ADT")
seu_chk <- NormalizeData(seu_chk, assay = "ADT", normalization.method = "CLR", margin = 2, verbose = FALSE)
adt_clr_seurat <- tryCatch(
  GetAssayData(seu_chk, assay = "ADT", layer = "data"),
  error = function(e) GetAssayData(seu_chk, assay = "ADT", slot = "data")
)
adt_clr_seurat <- as.matrix(adt_clr_seurat)

# Also check if companion CD4_T RDS exists and export its fine T-cell labels mapped by barcode
cd4_rds <- rds_files[grep("CD4_T", rds_files, ignore.case = TRUE)]
if (length(cd4_rds) > 0) {
  cat("Also inspecting companion CD4_T RDS:", cd4_rds[1], "\n")
  cd4_obj <- readRDS(cd4_rds[1])
  cd4_meta <- cd4_obj@meta.data
  cd4_meta$cell_id <- colnames(cd4_obj)
  write.csv(cd4_meta, file.path(out_dir, "cd4_t_metadata.csv"), row.names = FALSE)
  cat("CD4_T cells:", nrow(cd4_meta), "| cols:", paste(colnames(cd4_meta), collapse = ", "), "\n")
}

cat(sprintf("RNA matrix: %d genes x %d cells (nnz=%d)\n", nrow(rna_counts), ncol(rna_counts), length(rna_counts@x)))
cat(sprintf("ADT matrix: %d proteins x %d cells\n", nrow(adt_counts), ncol(adt_counts)))

writeMM(rna_counts, file.path(out_dir, "rna_counts.mtx"))
writeMM(adt_counts, file.path(out_dir, "adt_counts.mtx"))
writeLines(rownames(rna_counts), file.path(out_dir, "rna_genes.txt"))
writeLines(rownames(adt_counts), file.path(out_dir, "adt_proteins.txt"))
writeLines(common_cells, file.path(out_dir, "cell_ids.txt"))
write.csv(meta, file.path(out_dir, "cell_metadata.csv"), row.names = FALSE)

# Save first 100 cells of Seurat CLR for Python unit verification
write.csv(t(adt_clr_seurat[, seq_len(min(100, ncol(adt_clr_seurat))), drop = FALSE]),
          file.path(out_dir, "seurat_clr_check100.csv"), row.names = TRUE)

summary_info <- list(
  source_rds = target_rds,
  assays = as.list(assays),
  rna_assay = rna_assay,
  adt_assay = adt_assay,
  n_cells = length(common_cells),
  n_genes = nrow(rna_counts),
  n_proteins = nrow(adt_counts),
  metadata_columns = colnames(meta)
)
write_json(summary_info, file.path(out_dir, "export_summary.json"), auto_unbox = TRUE, pretty = TRUE)
cat("Export completed successfully to:", out_dir, "\n")
