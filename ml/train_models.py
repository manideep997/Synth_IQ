"""
SynthIQ Precision ML Training Pipeline
======================================
Trains, cross-validates, audits, and exports production ML models for:
  1. Organic Suzuki-Miyaura Cross-Coupling (Perera et al., 5,760 real reactions)
     - Target: Experimental HPLC UV Yield (%) + Yield Tier Classification
     - Models: Ridge, ExtraTrees, RandomForest, HistGradientBoosting, LightGBM,
               and Optimal Non-Negative Weighted Stacking Ensemble (5-Fold CV)
  2. Inorganic Ionic Exchange Reactions (564 reactions)
     - Target: Reaction Class (Double_Displacement, Precipitation, Gas_Evolution, Neutralization)
     - Models: LogisticRegression, ExtraTrees, RandomForest, LightGBM (5-Fold Stratified CV)
     - Also runs an honest predictability audit on continuous numeric targets.

Outputs:
  - ml/artifacts/organic_yield_ensemble.joblib
  - ml/artifacts/inorganic_classifier.joblib
  - ml/artifacts/training_report.json
  - js/model-data.js  (compact zero-latency browser inference bundle)
"""

from __future__ import annotations

import json
import os
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "ml" / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Domain-Chemistry Feature Tables (Organic Suzuki-Miyaura)
# ---------------------------------------------------------------------------
R1_CHEM = {
    "6-chloroquinoline": {"leaving_group": "Cl", "role": "Electrophile", "bde_score": 0.95, "short": "6-Cl-Q", "formula": "C9H6ClN"},
    "6-Bromoquinoline": {"leaving_group": "Br", "role": "Electrophile", "bde_score": 0.62, "short": "6-Br-Q", "formula": "C9H6BrN"},
    "6-Iodoquinoline": {"leaving_group": "I", "role": "Electrophile", "bde_score": 0.35, "short": "6-I-Q", "formula": "C9H6IN"},
    "6-triflatequinoline": {"leaving_group": "OTf", "role": "Electrophile", "bde_score": 0.50, "short": "6-OTf-Q", "formula": "C10H6F3NO3S"},
    "6-quinoline-boronic acid hydrochloride": {"leaving_group": "B(OH)2", "role": "Nucleophile", "bde_score": 0.55, "short": "6-Q-B(OH)2", "formula": "C9H8BNO2·HCl"},
    "Potassium quinoline-6-trifluoroborate": {"leaving_group": "BF3K", "role": "Nucleophile", "bde_score": 0.72, "short": "6-Q-BF3K", "formula": "C9H6BF3KN"},
    "6-Quinolineboronic acid pinacol ester": {"leaving_group": "Bpin", "role": "Nucleophile", "bde_score": 0.65, "short": "6-Q-Bpin", "formula": "C15H18BNO2"},
}

R2_CHEM = {
    "2a, Boronic Acid": {"partner_type": "Boronic Acid", "role": "Nucleophile", "polarity": 0.85, "short": "2a · Ar-B(OH)2"},
    "2b, Boronic Ester": {"partner_type": "Boronic Ester", "role": "Nucleophile", "polarity": 0.45, "short": "2b · Ar-Bpin"},
    "2c, Trifluoroborate": {"partner_type": "Trifluoroborate", "role": "Nucleophile", "polarity": 0.90, "short": "2c · Ar-BF3K"},
    "2d, Bromide": {"partner_type": "Aryl Bromide", "role": "Electrophile", "polarity": 0.25, "short": "2d · Ar-Br"},
}

LIGAND_CHEM = {
    "P(tBu)3":     {"family": "Trialkyl",       "denticity": 1, "sterics": 0.92, "donor": 0.95, "note": "Bulky electron-rich; excels at oxidative addition of Ar-Cl"},
    "P(Ph)3":      {"family": "Triaryl",        "denticity": 1, "sterics": 0.45, "donor": 0.45, "note": "Classic affordable benchmark ligand"},
    "AmPhos":      {"family": "Dialkylaryl",    "denticity": 1, "sterics": 0.75, "donor": 0.82, "note": "Air-stable electron-rich heterocyclic phosphine"},
    "P(Cy)3":      {"family": "Trialkyl",       "denticity": 1, "sterics": 0.85, "donor": 0.90, "note": "High basicity tri-cyclohexyl phosphine"},
    "P(o-Tol)3":   {"family": "Triaryl",        "denticity": 1, "sterics": 0.78, "donor": 0.50, "note": "Sterically hindered tri-o-tolyl phosphine"},
    "CataCXium A": {"family": "Dialkylaryl",    "denticity": 1, "sterics": 0.88, "donor": 0.92, "note": "Di(1-adamantyl)-n-butyl phosphine for tough couplings"},
    "SPhos":       {"family": "Buchwald Biaryl","denticity": 1, "sterics": 0.94, "donor": 0.88, "note": "Elite biaryl ligand for hindered substrates & Ar-Cl"},
    "dtbpf":       {"family": "Bidentate",      "denticity": 2, "sterics": 0.86, "donor": 0.86, "note": "1,1'-Bis(di-t-butylphosphino)ferrocene; resists protodeboronation"},
    "XPhos":       {"family": "Buchwald Biaryl","denticity": 1, "sterics": 0.98, "donor": 0.91, "note": "Ultra-bulky Buchwald ligand; premier general-purpose choice"},
    "dppf":        {"family": "Bidentate",      "denticity": 2, "sterics": 0.65, "donor": 0.60, "note": "Wide-bite-angle ferrocenyl ligand favoring reductive elimination"},
    "Xantphos":    {"family": "Bidentate",      "denticity": 2, "sterics": 0.82, "donor": 0.55, "note": "Rigid wide bite angle (108°); minimizes side reactions"},
    "None":        {"family": "Ligand-Free",    "denticity": 0, "sterics": 0.00, "donor": 0.00, "note": "No added phosphine ligand (baseline control)"},
}

REAGENT_CHEM = {
    "NaOH":   {"base_class": "Hydroxide", "pka_conj": 15.7, "strength": 0.95, "note": "Strong aqueous/soluble hydroxide base"},
    "KOH":    {"base_class": "Hydroxide", "pka_conj": 15.7, "strength": 0.96, "note": "Strong hydroxide base; rapid transmetallation"},
    "LiOtBu": {"base_class": "Alkoxide",  "pka_conj": 17.0, "strength": 0.99, "note": "Very strong organic-soluble tert-butoxide base"},
    "K3PO4":  {"base_class": "Phosphate", "pka_conj": 12.3, "strength": 0.68, "note": "Balanced mild inorganic base; tolerates esters/nitriles"},
    "NaHCO3": {"base_class": "Carbonate", "pka_conj": 10.3, "strength": 0.42, "note": "Gentle carbonate base; suppresses protodeboronation"},
    "CsF":    {"base_class": "Fluoride",  "pka_conj": 3.2,  "strength": 0.58, "note": "Anhydrous fluoride activator ideal for boronic esters/BF3K"},
    "Et3N":   {"base_class": "Amine",     "pka_conj": 10.8, "strength": 0.50, "note": "Soluble organic tertiary amine base"},
    "None":   {"base_class": "No Base",   "pka_conj": 0.0,  "strength": 0.00, "note": "Control without added base"},
}

SOLVENT_CHEM = {
    "MeCN":            {"norm": "MeCN",     "polarity": 37.5, "protic": 0, "bp_c": 82,  "water": 0, "note": "Polar aprotic acetonitrile"},
    "DMF":             {"norm": "DMF",      "polarity": 36.7, "protic": 0, "bp_c": 153, "water": 0, "note": "High-boiling polar aprotic amide"},
    "THF":             {"norm": "THF",      "polarity": 7.6,  "protic": 0, "bp_c": 66,  "water": 0, "note": "Ethereal aprotic tetrahydrofuran"},
    "THF_V2":          {"norm": "THF",      "polarity": 7.6,  "protic": 0, "bp_c": 66,  "water": 0, "note": "Tetrahydrofuran (plate V2)"},
    "MeOH":            {"norm": "MeOH",     "polarity": 32.7, "protic": 1, "bp_c": 65,  "water": 0, "note": "Polar protic methanol"},
    "MeOH/H2O_V2 9:1": {"norm": "MeOH/H2O", "polarity": 37.4, "protic": 1, "bp_c": 68,  "water": 1, "note": "Aqueous methanol co-solvent (9:1)"},
}


def engineer_organic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    r1 = df["Reactant_1_Name"].astype(str).str.strip()
    r2 = df["Reactant_2_Name"].astype(str).str.strip()
    lig = df["Ligand_Short_Hand"].fillna("None").astype(str).str.strip()
    reg = df["Reagent_1_Short_Hand"].fillna("None").astype(str).str.strip()
    sol_raw = df["Solvent_1_Short_Hand"].fillna("None").astype(str).str.strip()

    out["Reactant_1_Name"] = r1
    out["Reactant_2_Name"] = r2
    out["Ligand_Short_Hand"] = lig
    out["Reagent_1_Short_Hand"] = reg
    out["Solvent_Norm"] = sol_raw.map(lambda s: SOLVENT_CHEM.get(s, {}).get("norm", s))
    out["Solvent_Raw"] = sol_raw

    # Chemistry domain descriptors
    out["leaving_group"] = r1.map(lambda s: R1_CHEM.get(s, {}).get("leaving_group", "Other"))
    out["bde_score"] = r1.map(lambda s: R1_CHEM.get(s, {}).get("bde_score", 0.5))
    out["partner_type"] = r2.map(lambda s: R2_CHEM.get(s, {}).get("partner_type", "Other"))
    out["partner_polarity"] = r2.map(lambda s: R2_CHEM.get(s, {}).get("polarity", 0.5))
    out["inverted_polarity"] = r1.map(lambda s: 1 if R1_CHEM.get(s, {}).get("role") == "Nucleophile" else 0)

    out["ligand_family"] = lig.map(lambda s: LIGAND_CHEM.get(s, {}).get("family", "Other"))
    out["ligand_denticity"] = lig.map(lambda s: LIGAND_CHEM.get(s, {}).get("denticity", 0))
    out["ligand_sterics"] = lig.map(lambda s: LIGAND_CHEM.get(s, {}).get("sterics", 0.0))
    out["ligand_donor"] = lig.map(lambda s: LIGAND_CHEM.get(s, {}).get("donor", 0.0))

    out["base_class"] = reg.map(lambda s: REAGENT_CHEM.get(s, {}).get("base_class", "Other"))
    out["base_pka"] = reg.map(lambda s: REAGENT_CHEM.get(s, {}).get("pka_conj", 0.0))
    out["base_strength"] = reg.map(lambda s: REAGENT_CHEM.get(s, {}).get("strength", 0.0))

    out["sol_polarity"] = sol_raw.map(lambda s: SOLVENT_CHEM.get(s, {}).get("polarity", 20.0))
    out["sol_protic"] = sol_raw.map(lambda s: SOLVENT_CHEM.get(s, {}).get("protic", 0))
    out["sol_bp_c"] = sol_raw.map(lambda s: SOLVENT_CHEM.get(s, {}).get("bp_c", 80))
    out["sol_water"] = sol_raw.map(lambda s: SOLVENT_CHEM.get(s, {}).get("water", 0))

    # Pairwise chemical interaction features (huge lift for tree & linear models)
    out["pair_r1_r2"] = r1 + " | " + r2
    out["pair_lg_ligfam"] = out["leaving_group"] + " | " + out["ligand_family"]
    out["pair_lig_sol"] = lig + " | " + out["Solvent_Norm"]
    out["pair_reg_sol"] = reg + " | " + out["Solvent_Norm"]
    out["pair_lig_reg"] = lig + " | " + reg
    out["pair_partner_reg"] = out["partner_type"] + " | " + reg
    out["steric_x_donor"] = out["ligand_sterics"] * out["ligand_donor"]
    out["bde_x_donor"] = out["bde_score"] * out["ligand_donor"]

    return out


# ---------------------------------------------------------------------------
# 2. Inorganic Chemical Ion Parser & Domain Rules
# ---------------------------------------------------------------------------
def parse_inorganic_ions(formula: str):
    s = str(formula).strip()
    if s in {"HCl", "HBr", "HI", "HNO3", "H2SO4"}:
        return "H", s[1:]
    if s in {"NaOH", "KOH", "LiOH", "Ca(OH)2", "Ba(OH)2"}:
        cat = re.match(r"^[A-Z][a-z]?", s).group(0)
        return cat, "OH"
    if s == "NH3":
        return "NH4", "NH2"
    if s.startswith("NH4"):
        if "CO" in s:
            return "NH4", "CO3"
        return "NH4", s.replace("NH4", "").lstrip("2")
    for anion in ["CO3", "NO3", "SO4", "Cl", "Br", "I"]:
        if anion in s:
            idx = s.index(anion)
            cat_raw = s[:idx]
            cat = re.sub(r"\d+$", "", cat_raw).rstrip("(")
            return cat or "Other", anion
    return "Other", "Other"


def inorganic_reaction_class(product: str) -> str:
    p = str(product)
    if "CO2" in p:
        return "Gas_Evolution"
    if "H2O" in p:
        return "Neutralization"
    if any(x in p for x in ["AgCl", "AgBr", "AgI", "BaCO3", "CaCO3", "CuCO3", "FeCO3", "ZnCO3", "MgCO3"]):
        return "Precipitation"
    return "Double_Displacement"


def engineer_inorganic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    r1 = df["Reactant_1_Name"].astype(str).str.strip()
    r2 = df["Reactant_2_Name"].astype(str).str.strip()

    p1 = r1.map(parse_inorganic_ions)
    p2 = r2.map(parse_inorganic_ions)

    out["Reactant_1_Name"] = r1
    out["Reactant_2_Name"] = r2
    out["cat1"] = p1.map(lambda x: x[0])
    out["an1"] = p1.map(lambda x: x[1])
    out["cat2"] = p2.map(lambda x: x[0])
    out["an2"] = p2.map(lambda x: x[1])

    out["has_acid"] = ((out["cat1"] == "H") | (out["cat2"] == "H")).astype(int)
    out["has_base"] = ((out["an1"] == "OH") | (out["an2"] == "OH")).astype(int)
    out["has_carbonate"] = ((out["an1"] == "CO3") | (out["an2"] == "CO3")).astype(int)
    out["has_silver"] = ((out["cat1"] == "Ag") | (out["cat2"] == "Ag")).astype(int)
    out["has_halide"] = (out["an1"].isin(["Cl", "Br", "I"]) | out["an2"].isin(["Cl", "Br", "I"])).astype(int)
    out["acid_base"] = (out["has_acid"] & out["has_base"]).astype(int)
    out["acid_carbonate"] = (out["has_acid"] & out["has_carbonate"]).astype(int)
    out["silver_halide"] = (out["has_silver"] & out["has_halide"]).astype(int)
    out["insoluble_carbonate"] = (
        out["has_carbonate"] & (out["cat1"].isin(["Ba", "Ca", "Cu", "Fe", "Zn", "Mg", "Ag"]) | out["cat2"].isin(["Ba", "Ca", "Cu", "Fe", "Zn", "Mg", "Ag"]))
    ).astype(int)
    out["same_anion"] = (out["an1"] == out["an2"]).astype(int)
    out["same_cation"] = (out["cat1"] == out["cat2"]).astype(int)
    return out


# Stoichiometric product formula builder for clean chemically correct displays
CATION_CHARGE = {
    "H": 1, "Li": 1, "Na": 1, "K": 1, "Ag": 1, "NH4": 1,
    "Mg": 2, "Ca": 2, "Ba": 2, "Fe": 2, "Cu": 2, "Zn": 2,
    "Al": 3,
}
ANION_CHARGE = {"Cl": 1, "Br": 1, "I": 1, "OH": 1, "NO3": 1, "CO3": 2, "SO4": 2}
POLY_ANIONS = {"OH", "NO3", "CO3", "SO4"}
POLY_CATIONS = {"NH4"}


def make_salt(cat: str, an: str) -> str:
    if cat == "H" and an == "OH":
        return "H₂O"
    if cat == "H" and an == "CO3":
        return "H₂O + CO₂↑"
    c_q = CATION_CHARGE.get(cat, 1)
    a_q = ANION_CHARGE.get(an, 1)
    from math import gcd
    g = gcd(c_q, a_q)
    nc, na = a_q // g, c_q // g
    sub = lambda n: "".join("₀₁₂₃₄₅₆₇₈₉"[int(d)] for d in str(n)) if n > 1 else ""
    c_str = f"({cat}){sub(nc)}" if nc > 1 and cat in POLY_CATIONS else f"{cat}{sub(nc)}"
    a_str = f"({an}){sub(na)}" if na > 1 and an in POLY_ANIONS else f"{an}{sub(na)}"
    return f"{c_str}{a_str}"


def predict_balanced_inorganic_product(r1: str, r2: str) -> tuple[str, str]:
    c1, a1 = parse_inorganic_ions(r1)
    c2, a2 = parse_inorganic_ions(r2)
    if c1 == "Other" or c2 == "Other" or a1 == "Other" or a2 == "Other":
        return f"{r1} + {r2} (complex)", "Double_Displacement"
    if a1 == a2 or c1 == c2:
        return f"No net exchange ({r1} / {r2})", "Double_Displacement"
    p1 = make_salt(c1, a2)
    p2 = make_salt(c2, a1)
    eq = f"{p1} + {p2}"
    if "CO₂" in eq:
        return eq, "Gas_Evolution"
    if "H₂O" in eq:
        return eq, "Neutralization"
    if any(x in eq for x in ["AgCl", "AgBr", "AgI", "BaCO₃", "CaCO₃", "CuCO₃", "FeCO₃", "ZnCO₃", "MgCO₃", "BaSO₄"]):
        return eq, "Precipitation"
    return eq, "Double_Displacement"


def yield_tier(y: float) -> str:
    if y < 25:
        return "Low"
    if y < 60:
        return "Moderate"
    return "High"


# ---------------------------------------------------------------------------
# 3. Main Training & Export Routine
# ---------------------------------------------------------------------------
def train_organic():
    print("\n=== TRAINING ORGANIC SUZUKI-MIYAURA YIELD MODELS ===")
    df = pd.read_excel(ROOT / "Organic_dataset.xlsx")
    X = engineer_organic_features(df)
    y = df["Product_Yield_PCT_Area_UV"].values.astype(float)

    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre_ohe = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    # Models to benchmark with rigorous 5-Fold CV
    model_defs = {
        "Ridge Baseline": Ridge(alpha=3.0),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=180, max_features=0.65, min_samples_leaf=2, random_state=42, n_jobs=4
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=220, max_features=0.55, min_samples_leaf=1, random_state=42, n_jobs=4
        ),
        "HistGBDT": HistGradientBoostingRegressor(
            max_iter=450, learning_rate=0.05, max_leaf_nodes=48, min_samples_leaf=10,
            l2_regularization=1.2, random_state=42
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=650, learning_rate=0.048, num_leaves=63, min_child_samples=8,
            subsample=0.88, subsample_freq=1, colsample_bytree=0.82,
            reg_alpha=0.15, reg_lambda=1.5, random_state=42, verbose=-1, n_jobs=4
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = {name: np.zeros(len(df)) for name in model_defs}
    leaderboard = []

    for name, est in model_defs.items():
        for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
            pipe = Pipeline([("pre", pre_ohe), ("model", est)])
            pipe.fit(X.iloc[tr_idx], y[tr_idx])
            oof_preds[name][va_idx] = np.clip(pipe.predict(X.iloc[va_idx]), 0.0, 100.0)

        p = oof_preds[name]
        r2 = r2_score(y, p)
        mae = mean_absolute_error(y, p)
        rmse = float(np.sqrt(mean_squared_error(y, p)))
        tier_acc = accuracy_score([yield_tier(v) for v in y], [yield_tier(v) for v in p])
        leaderboard.append({
            "model": name,
            "r2": round(float(r2), 4),
            "mae": round(float(mae), 2),
            "rmse": round(rmse, 2),
            "tierAcc": round(float(tier_acc), 4),
        })
        print(f"  {name:16s} | R²={r2:.4f} | MAE={mae:.2f}% | RMSE={rmse:.2f}% | TierAcc={tier_acc:.4f}")

    # Optimal non-negative convex stacking weights on OOF predictions
    names = list(model_defs.keys())
    P_mat = np.column_stack([oof_preds[n] for n in names])

    def loss(w):
        return float(np.mean((P_mat @ w - y) ** 2))

    res = minimize(
        loss,
        x0=np.ones(len(names)) / len(names),
        bounds=[(0, 1)] * len(names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    weights = res.x
    ens_oof = np.clip(P_mat @ weights, 0.0, 100.0)
    ens_std = np.std(P_mat, axis=1)

    ens_r2 = float(r2_score(y, ens_oof))
    ens_mae = float(mean_absolute_error(y, ens_oof))
    ens_rmse = float(np.sqrt(mean_squared_error(y, ens_oof)))
    ens_tier_acc = float(accuracy_score([yield_tier(v) for v in y], [yield_tier(v) for v in ens_oof]))

    # Top-K recommendation hit rate across the 15 R1×R2 plates
    top1_actuals, best_actuals, top5_hits = [], [], []
    df_eval = df.copy()
    df_eval["pred"] = ens_oof
    for _, grp in df_eval.groupby(["Reactant_1_Name", "Reactant_2_Name"]):
        best_true = grp["Product_Yield_PCT_Area_UV"].max()
        top_pred_row = grp.sort_values("pred", ascending=False).iloc[0]
        top5_true = set(grp.sort_values("Product_Yield_PCT_Area_UV", ascending=False).head(5).index)
        top5_pred = set(grp.sort_values("pred", ascending=False).head(5).index)
        best_actuals.append(best_true)
        top1_actuals.append(top_pred_row["Product_Yield_PCT_Area_UV"])
        top5_hits.append(len(top5_true & top5_pred) > 0)

    leaderboard.append({
        "model": "Stacked Ensemble",
        "r2": round(ens_r2, 4),
        "mae": round(ens_mae, 2),
        "rmse": round(ens_rmse, 2),
        "tierAcc": round(ens_tier_acc, 4),
    })
    print(f"  {'Stacked Ensemble':16s} | R²={ens_r2:.4f} | MAE={ens_mae:.2f}% | RMSE={ens_rmse:.2f}% | TierAcc={ens_tier_acc:.4f}")
    print(f"  Ensemble weights: {dict(zip(names, [round(float(w), 3) for w in weights]))}")
    print(f"  Avg Top-1 Rec Actual Yield: {np.mean(top1_actuals):.1f}% vs Plate Best {np.mean(best_actuals):.1f}% | Top-5 Overlap: {np.mean(top5_hits)*100:.0f}%")

    # Fit final production models on 100% of data for deployment artifact + interpretability
    final_pipes = {}
    for name, est in model_defs.items():
        pipe = Pipeline([("pre", pre_ohe), ("model", est)])
        pipe.fit(X, y)
        final_pipes[name] = pipe

    joblib.dump(
        {"pipes": final_pipes, "weights": dict(zip(names, [float(w) for w in weights])), "features": list(X.columns)},
        ARTIFACTS / "organic_yield_ensemble.joblib",
    )

    # Grouped feature importance via LightGBM permutation importance on raw features
    lgb_pipe = final_pipes["LightGBM"]
    base_feats = [
        ("Ligand", ["Ligand_Short_Hand", "ligand_family", "ligand_denticity", "ligand_sterics", "ligand_donor", "pair_lig_sol", "pair_lig_reg", "pair_lg_ligfam", "steric_x_donor", "bde_x_donor"]),
        ("Reagent / Base", ["Reagent_1_Short_Hand", "base_class", "base_pka", "base_strength", "pair_reg_sol", "pair_lig_reg", "pair_partner_reg"]),
        ("Solvent System", ["Solvent_Norm", "Solvent_Raw", "sol_polarity", "sol_protic", "sol_bp_c", "sol_water", "pair_lig_sol", "pair_reg_sol"]),
        ("Electrophile / R1", ["Reactant_1_Name", "leaving_group", "bde_score", "inverted_polarity", "pair_r1_r2", "pair_lg_ligfam", "bde_x_donor"]),
        ("Coupling Partner / R2", ["Reactant_2_Name", "partner_type", "partner_polarity", "pair_r1_r2", "pair_partner_reg"]),
    ]
    sample_idx = np.random.RandomState(42).choice(len(X), size=1200, replace=False)
    Xs = X.iloc[sample_idx].copy()
    ys = y[sample_idx]
    base_score = r2_score(ys, lgb_pipe.predict(Xs))
    rng = np.random.RandomState(42)
    importances = []
    for label, cols in base_feats:
        drops = []
        for _ in range(5):
            Xp = Xs.copy()
            perm = rng.permutation(len(Xp))
            for col in cols:
                Xp[col] = Xp[col].values[perm]
            drops.append(max(0.0, base_score - r2_score(ys, lgb_pipe.predict(Xp))))
        importances.append({"feature": label, "impact": round(float(np.mean(drops)), 4)})
    max_imp = max(i["impact"] for i in importances) or 1.0
    for i in importances:
        i["pct"] = round(i["impact"] / max_imp * 100, 1)
    importances.sort(key=lambda x: x["impact"], reverse=True)

    # Compact browser matrix: for all 15 R1×R2 pairs, store exact OOF predictions + actuals
    r1_list = sorted(X["Reactant_1_Name"].unique().tolist())
    r2_list = sorted(X["Reactant_2_Name"].unique().tolist())
    lig_list = sorted(X["Ligand_Short_Hand"].unique().tolist())
    reg_list = sorted(X["Reagent_1_Short_Hand"].unique().tolist())
    sol_list = sorted(X["Solvent_Raw"].unique().tolist())

    # Encode each reaction row as compact array: [r1_i, r2_i, lig_i, reg_i, sol_i, oof_pred, unc_std, actual_yield, temp_C, pH, pressure_atm]
    rows = []
    product_map = {}
    for idx in range(len(df)):
        r1_v = X.at[idx, "Reactant_1_Name"]
        r2_v = X.at[idx, "Reactant_2_Name"]
        product_map[f"{r1_list.index(r1_v)}|{r2_list.index(r2_v)}"] = str(df.at[idx, "Product"]).replace(" (Suzuki coupling product)", "")
        rows.append([
            r1_list.index(r1_v),
            r2_list.index(r2_v),
            lig_list.index(X.at[idx, "Ligand_Short_Hand"]),
            reg_list.index(X.at[idx, "Reagent_1_Short_Hand"]),
            sol_list.index(X.at[idx, "Solvent_Raw"]),
            round(float(ens_oof[idx]), 2),
            round(float(ens_std[idx]), 2),
            round(float(y[idx]), 2),
            round(float(df.at[idx, "temperature_C_est"]), 1),
            round(float(df.at[idx, "pH_est"]), 2),
            round(float(df.at[idx, "pressure_atm_est"]), 3),
        ])

    # Clean pair-level product lookup (most frequent experimental product string)
    pair_products = {}
    for (r1_v, r2_v), grp in df.assign(r1c=X["Reactant_1_Name"], r2c=X["Reactant_2_Name"]).groupby(["r1c", "r2c"]):
        top_prod = grp["Product"].value_counts().index[0].replace(" (Suzuki coupling product)", "")
        pair_products[f"{r1_list.index(r1_v)}|{r2_list.index(r2_v)}"] = top_prod

    # Sample 240 points for Actual vs Predicted scatter plot
    sc_idx = np.random.RandomState(7).choice(len(df), size=240, replace=False)
    scatter = [[round(float(y[i]), 1), round(float(ens_oof[i]), 1)] for i in sc_idx]

    # Condition means by ligand / reagent / solvent for analytics charts
    lig_means = df.assign(lig=X["Ligand_Short_Hand"]).groupby("lig")["Product_Yield_PCT_Area_UV"].agg(["mean", "median", "max"]).round(1)
    sol_means = df.assign(sol=X["Solvent_Norm"]).groupby("sol")["Product_Yield_PCT_Area_UV"].agg(["mean", "median", "max"]).round(1)
    reg_means = df.assign(reg=X["Reagent_1_Short_Hand"]).groupby("reg")["Product_Yield_PCT_Area_UV"].agg(["mean", "median", "max"]).round(1)

    return {
        "stats": {
            "nRows": int(len(df)),
            "nPairs": len(pair_products),
            "r2": round(ens_r2, 4),
            "mae": round(ens_mae, 2),
            "rmse": round(ens_rmse, 2),
            "tierAcc": round(ens_tier_acc, 4),
            "top1ActualAvg": round(float(np.mean(top1_actuals)), 1),
            "plateBestAvg": round(float(np.mean(best_actuals)), 1),
            "top5HitPct": round(float(np.mean(top5_hits) * 100), 1),
            "meanYield": round(float(y.mean()), 1),
            "weights": {k: round(float(v), 3) for k, v in zip(names, weights)},
        },
        "leaderboard": leaderboard,
        "featureImportances": importances,
        "scatter": scatter,
        "r1": r1_list,
        "r2": r2_list,
        "ligands": lig_list,
        "reagents": reg_list,
        "solvents": sol_list,
        "r1Meta": {k: R1_CHEM.get(k, {"leaving_group": "Other", "role": "Other", "bde_score": 0.5, "short": k, "formula": ""}) for k in r1_list},
        "r2Meta": {k: R2_CHEM.get(k, {"partner_type": "Other", "role": "Other", "polarity": 0.5, "short": k}) for k in r2_list},
        "ligandMeta": {k: LIGAND_CHEM.get(k, {"family": "Other", "denticity": 1, "sterics": 0.5, "donor": 0.5, "note": ""}) for k in lig_list},
        "reagentMeta": {k: REAGENT_CHEM.get(k, {"base_class": "Other", "pka_conj": 7.0, "strength": 0.5, "note": ""}) for k in reg_list},
        "solventMeta": {k: SOLVENT_CHEM.get(k, {"norm": k, "polarity": 20.0, "protic": 0, "bp_c": 80, "water": 0, "note": ""}) for k in sol_list},
        "pairProducts": pair_products,
        "ligandStats": [{"name": k, "mean": float(r["mean"]), "median": float(r["median"]), "max": float(r["max"])} for k, r in lig_means.sort_values("mean", ascending=False).iterrows()],
        "solventStats": [{"name": k, "mean": float(r["mean"]), "median": float(r["median"]), "max": float(r["max"])} for k, r in sol_means.sort_values("mean", ascending=False).iterrows()],
        "reagentStats": [{"name": k, "mean": float(r["mean"]), "median": float(r["median"]), "max": float(r["max"])} for k, r in reg_means.sort_values("mean", ascending=False).iterrows()],
        "rows": rows,
    }


def train_inorganic():
    print("\n=== TRAINING INORGANIC REACTION CLASSIFIER ===")
    df = pd.read_excel(ROOT / "inorganic_dataset.xlsx")
    X = engineer_inorganic_features(df)
    y_cls = df["Product"].map(inorganic_reaction_class)
    classes = sorted(y_cls.unique().tolist())

    cat_cols = ["Reactant_1_Name", "Reactant_2_Name", "cat1", "an1", "cat2", "an2"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols),
    ])

    clf_defs = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=4.0),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=220, random_state=42, n_jobs=4),
        "RandomForest": RandomForestClassifier(n_estimators=240, random_state=42, n_jobs=4),
        "LightGBM": LGBMClassifier(n_estimators=180, learning_rate=0.05, num_leaves=15, random_state=42, verbose=-1, n_jobs=4),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    leaderboard = []
    best_name, best_f1, best_oof = "", -1.0, None

    for name, est in clf_defs.items():
        oof = np.empty(len(df), dtype=object)
        for tr_idx, va_idx in skf.split(X, y_cls):
            pipe = Pipeline([("pre", pre), ("model", est)])
            pipe.fit(X.iloc[tr_idx], y_cls.iloc[tr_idx])
            oof[va_idx] = pipe.predict(X.iloc[va_idx])
        acc = float(accuracy_score(y_cls, oof))
        f1 = float(f1_score(y_cls, oof, average="macro"))
        leaderboard.append({"model": name, "accuracy": round(acc, 4), "macroF1": round(f1, 4)})
        print(f"  {name:20s} | Acc={acc:.4f} | Macro-F1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_oof = oof

    cm = confusion_matrix(y_cls, best_oof, labels=classes).tolist()

    # Audit yield predictability honestly
    pre_y = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Reactant_1_Name", "Reactant_2_Name"]),
        ("num", "passthrough", ["Reactant_1_eq", "Reactant_2_eq", "temperature_C_est", "pressure_atm_est", "pH_est"]),
    ])
    y_vals = df["Product_Yield_PCT_Area_UV"].values
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_oof = np.zeros(len(df))
    for tr_idx, va_idx in kf.split(df):
        p = Pipeline([("pre", pre_y), ("m", RandomForestRegressor(n_estimators=180, random_state=42, n_jobs=-1))])
        p.fit(df.iloc[tr_idx], y_vals[tr_idx])
        y_oof[va_idx] = p.predict(df.iloc[va_idx])
    yield_r2_audit = float(r2_score(y_vals, y_oof))
    print(f"  Honest Audit - Inorganic Yield R²: {yield_r2_audit:.4f} (synthetic uniform distribution)")

    # Fit best production classifier on full dataset
    best_pipe = Pipeline([("pre", pre), ("model", clf_defs[best_name])])
    best_pipe.fit(X, y_cls)
    joblib.dump({"pipe": best_pipe, "classes": classes, "modelName": best_name}, ARTIFACTS / "inorganic_classifier.joblib")

    # Export empirical examples & reactants
    r1_list = sorted(df["Reactant_1_Name"].unique().tolist())
    r2_list = sorted(df["Reactant_2_Name"].unique().tolist())
    records = {}
    for _, row in df.iterrows():
        key = f"{row['Reactant_1_Name']}|{row['Reactant_2_Name']}"
        bal_prod, cls_name = predict_balanced_inorganic_product(row["Reactant_1_Name"], row["Reactant_2_Name"])
        rec = {
            "product": bal_prod,
            "rawProduct": str(row["Product"]),
            "rxnClass": cls_name,
            "catalyst": "None" if pd.isna(row["Catalyst_1_Short_Hand"]) else str(row["Catalyst_1_Short_Hand"]),
            "ligand": "None" if pd.isna(row["Ligand_Short_Hand"]) else str(row["Ligand_Short_Hand"]),
            "reagent": str(row["Reagent_1_Short_Hand"]),
            "solvent": str(row["Solvent_1_Short_Hand"]),
            "yield": round(float(row["Product_Yield_PCT_Area_UV"]), 2),
            "temp": round(float(row["temperature_C_est"]), 1),
            "pressure": round(float(row["pressure_atm_est"]), 2),
            "ph": round(float(row["pH_est"]), 2),
        }
        if key not in records or rec["yield"] > records[key]["yield"]:
            records[key] = rec

    # Sample distribution stats
    class_dist = {c: int((y_cls == c).sum()) for c in classes}
    return {
        "stats": {
            "nRows": int(len(df)),
            "bestModel": best_name,
            "accuracy": round(float(accuracy_score(y_cls, best_oof)), 4),
            "macroF1": round(best_f1, 4),
            "yieldR2Audit": round(yield_r2_audit, 4),
            "meanYield": round(float(y_vals.mean()), 1),
            "meanTemp": round(float(df["temperature_C_est"].mean()), 1),
            "meanPh": round(float(df["pH_est"].mean()), 2),
            "meanPressure": round(float(df["pressure_atm_est"].mean()), 2),
        },
        "classes": classes,
        "classDist": class_dist,
        "confusionMatrix": cm,
        "leaderboard": leaderboard,
        "r1": r1_list,
        "r2": r2_list,
        "records": records,
    }


def main():
    organic = train_organic()
    inorganic = train_inorganic()

    report = {
        "organic": {k: v for k, v in organic.items() if k != "rows"},
        "inorganic": {k: v for k, v in inorganic.items() if k != "records"},
    }
    (ARTIFACTS / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write compact browser inference bundle
    bundle = {
        "organic": organic,
        "inorganic": inorganic,
    }
    js_path = ROOT / "js" / "model-data.js"
    js_path.write_text(
        "// Auto-generated by ml/train_models.py — real 5-fold cross-validated ML predictions\n"
        "window.SYNTH_MODEL_DATA = " + json.dumps(bundle, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    size_kb = js_path.stat().st_size / 1024
    print(f"\nDONE! Saved js/model-data.js ({size_kb:.1f} KB) and ml/artifacts/*.joblib")


if __name__ == "__main__":
    main()
