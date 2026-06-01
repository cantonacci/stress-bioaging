library(mice); library(readxl)


# IMPUTE BIOMARKERS -------------------------------------------------------

bio <- read_excel("~/Documents/BrainAge/ELS/BioAgingComposite/Biomarkers_raw.xlsx")

# --- Separate ID so it never enters the imputation model ---
subID    <- bio[, 1, drop=FALSE]          # keep as data.frame, 1 col
bio_data <- bio[, 2:ncol(bio)]
bio_data <- as.data.frame(lapply(bio_data, as.numeric))

# --- Protect structural CRP missings (T1/T2 never collected) ---
crp_cols   <- grep("crp|CRP", names(bio_data), ignore.case=TRUE, value=TRUE)
t1t2_crp   <- crp_cols[grepl("t1|t2", crp_cols, ignore.case=TRUE)]
cat("Blocking imputation for:", paste(t1t2_crp, collapse=", "), "\n")

where_mat  <- make.where(bio_data)        # TRUE = impute this cell
where_mat[, t1t2_crp] <- FALSE           # never impute structural missings

# --- Run MICE on biomarker data only ---
imp <- mice(bio_data,
            m         = 10,
            method    = "pmm",
            maxit     = 10,
            seed      = 42,
            where     = where_mat,
            printFlag = TRUE)

# --- Pool: average numeric columns (safe now — no character cols) ---
completed <- Reduce("+", lapply(1:5, function(i) complete(imp, i))) / 5

# --- Belt-and-suspenders: restore structural CRP missings ---
completed[, t1t2_crp] <- NA

# --- Reattach subID ---
completed_final <- cbind(subID, completed)

write.csv(completed_final, "biomarkers_mice_imputed_R.csv", row.names=FALSE)
cat("Done. Rows:", nrow(completed_final), "  Cols:", ncol(completed_final), "\n")




# IMPUTE STRESSORS -------------------------------------------------------
stress <- read_excel("~/Documents/BrainAge/ELS/BioAgingComposite/Stressors.xlsx")

# --- Separate ID so it never enters the imputation model ---
subID    <- stress[, 1, drop=FALSE]          # keep as data.frame, 1 col
stress_data <- stress[, 2:ncol(stress)]
stress_data <- as.data.frame(lapply(stress_data, as.numeric))

# --- Run MICE on biomarker data only ---
imp <- mice(stress_data,
            m         = 10,
            method    = "pmm",
            maxit     = 10,
            seed      = 42,
            printFlag = TRUE)

# --- Pool: average numeric columns (safe now — no character cols) ---
completed <- Reduce("+", lapply(1:5, function(i) complete(imp, i))) / 5

# --- Reattach subID ---
completed_final <- cbind(subID, completed)

write.csv(completed_final, "stressors_mice_imputed_R.csv", row.names=FALSE)
cat("Done. Rows:", nrow(completed_final), "  Cols:", ncol(completed_final), "\n")
