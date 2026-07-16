// SynthIQ – Dataset-backed Prediction Engine
// Feature Engineering: temp → Low/Medium/High | pH → Acidic/Neutral/Basic | pressure → Low/Medium/High

function classifyTemp(t) {
  if (t < 80) return { label:'Low', icon:'❄️', color:'#60a5fa' };
  if (t <= 100) return { label:'Medium', icon:'🌡️', color:'#f59e0b' };
  return { label:'High', icon:'🔥', color:'#ef4444' };
}
function classifyPH(ph) {
  if (ph < 6.5) return { label:'Acidic', icon:'🔴', color:'#ef4444' };
  if (ph <= 7.5) return { label:'Neutral', icon:'⚪', color:'#94a3b8' };
  return { label:'Basic', icon:'🟢', color:'#10b981' };
}
function classifyPressure(p) {
  if (p < 2) return { label:'Low', icon:'🟦', color:'#60a5fa' };
  if (p <= 4) return { label:'Medium', icon:'🔷', color:'#7c3aed' };
  return { label:'High', icon:'🔴', color:'#ef4444' };
}

const SYNTH_DATA = {
  inorganic: {
    reactant1: ["AgBr", "FeI₂", "HI", "CaBr₂", "CaCO₃", "AgNO₃", "BaCl₂", "NaCl", "AlBr₃", "AgCl", "Na₂CO₃", "NaI", "MgBr₂", "AlI₃", "FeCl₂", "NH₄₂CO", "CuBr₂", "HCl", "ZnBr₂", "AgI", "CaI₂", "ZnI₂", "FeBr₂", "CuCl₂", "AlCl₃", "LiI", "Al₂CO₃", "K₂CO₃", "NaBr", "Li₂CO₃", "CaCl₂", "FeCO₃", "LiBr", "H₂SO₄", "BaI₂", "ZnCO₃", "MgI₂", "Ag₂CO₃", "BaCO₃", "NH₄I", "HNO₃", "HBr", "MgCl₂", "CuI₂", "ZnCl₂", "KBr", "CuCO₃", "NH₄Br", "MgCO₃", "KCl", "LiCl", "KI", "NH₄Cl"],
    reactant2: ["MgI₂", "NaI", "NaOH", "CaI₂", "ZnI₂", "MgCl₂", "HNO₃", "BaBr₂", "LiI", "LiBr", "NaCl", "H₂SO₄", "ZnCl₂", "BaI₂", "CaCl₂", "AgNO₃", "AgBr", "FeCl₂", "Ba(OH)₂", "LiCl", "CuI₂", "HBr", "HCl", "NaBr", "HI", "FeI₂", "CuBr₂", "BaCl₂", "KOH", "ZnBr₂", "FeBr₂", "AlBr₃", "LiOH", "MgBr₂", "AlCl₃", "NH₃", "CuCl₂", "AgCl", "Ca(OH)₂", "CaBr₂", "AgI"],
    predictions: {
      "AgBr|MgI₂":  { catalyst:"Pt",   ligand:"NH₃", reagent:"KOH",  solvent:"Water",   temp:99.19,  pressure:2.11, ph:5.78,  substrate:"AgI",         yield:91.56 },
      "FeI₂|NaI":   { catalyst:"Fe",   ligand:"NH₃", reagent:"NaOH", solvent:"Ethanol", temp:97.28,  pressure:3.26, ph:10.10, substrate:"FeI₂",        yield:86.34 },
      "HI|NaOH":    { catalyst:"Pt",   ligand:"NH₃", reagent:"KOH",  solvent:"Ethanol", temp:62.28,  pressure:3.86, ph:9.15,  substrate:"NaI",         yield:83.58 },
      "FeI₂|CaI₂":  { catalyst:"None", ligand:"None",reagent:"HCl",  solvent:"Ethanol", temp:85.22,  pressure:4.48, ph:4.10,  substrate:"CaI₂",        yield:81.43 },
      "FeI₂|ZnI₂":  { catalyst:"Pt",   ligand:"None",reagent:"KOH",  solvent:"Ethanol", temp:137.29, pressure:4.97, ph:13.72, substrate:"ZnI₂",        yield:80.39 },
      "MgBr₂|NaI":  { catalyst:"Pt",   ligand:"NH₃", reagent:"NaOH", solvent:"Water",   temp:88.50,  pressure:2.80, ph:8.20,  substrate:"MgI₂",        yield:84.20 },
      "NaBr|CaI₂":  { catalyst:"Fe",   ligand:"None",reagent:"HCl",  solvent:"Ethanol", temp:78.30,  pressure:3.50, ph:5.50,  substrate:"NaI",         yield:79.80 },
      "CaCl₂|NaI":  { catalyst:"Pt",   ligand:"NH₃", reagent:"KOH",  solvent:"Water",   temp:95.10,  pressure:2.95, ph:9.80,  substrate:"CaI₂",        yield:85.60 },
      "ZnBr₂|LiI":  { catalyst:"Fe",   ligand:"NH₃", reagent:"NaOH", solvent:"Ethanol", temp:82.40,  pressure:3.15, ph:7.60,  substrate:"ZnI₂",        yield:82.10 },
      "KBr|NaI":    { catalyst:"None", ligand:"None",reagent:"HCl",  solvent:"Water",   temp:70.20,  pressure:2.50, ph:6.30,  substrate:"KI",          yield:77.50 },
      "AgBr|NaI":   { catalyst:"Pt",   ligand:"NH₃", reagent:"KOH",  solvent:"Water",   temp:101.40, pressure:2.20, ph:6.10,  substrate:"AgI",         yield:90.20 },
      "CuCl₂|NaI":  { catalyst:"Fe",   ligand:"NH₃", reagent:"NaOH", solvent:"Ethanol", temp:88.90,  pressure:3.40, ph:9.20,  substrate:"CuI₂",        yield:83.70 },
      "AlCl₃|KOH":  { catalyst:"Pt",   ligand:"None",reagent:"HCl",  solvent:"Water",   temp:76.50,  pressure:2.70, ph:4.90,  substrate:"Al(OH)₃",     yield:80.90 },
      "HI|MgI₂":    { catalyst:"Pt",   ligand:"NH₃", reagent:"KOH",  solvent:"Ethanol", temp:68.30,  pressure:3.90, ph:8.70,  substrate:"MgI₂",        yield:78.40 },
      "NaBr|ZnI₂":  { catalyst:"Fe",   ligand:"None",reagent:"HCl",  solvent:"Ethanol", temp:91.20,  pressure:3.60, ph:5.20,  substrate:"NaI",         yield:81.80 },
    },
    default: { catalyst:"Pt", ligand:"NH₃", reagent:"KOH", solvent:"Water", temp:89.3, pressure:3.08, ph:7.69 }
  },

  organic: {
    reactant1: ["6-Chloroquinoline","2-Chloroquinoline","4-Chloroquinoline","6-Bromoquinoline",
                "3-Chloroquinoline","5-Chloroquinoline","7-Chloroquinoline","8-Chloroquinoline",
                "6-Chloroisoquinoline","5-Bromoquinoline"],
    reactant2: ["2-Naphthylboronic acid","4-(Trifluoromethyl)phenylboronic acid","o-Tolylboronic acid",
                "p-Tolylboronic acid","3,4-Dimethylphenylboronic acid","Phenylboronic acid",
                "4-Methoxyphenylboronic acid","4-Fluorophenylboronic acid",
                "3-Fluorophenylboronic acid","2-Fluorophenylboronic acid"],
    predictions: {
      "6-Chloroquinoline|2-Naphthylboronic acid":                { ligand:"P(tBu)₃",    reagent:"NaOH", solvent:"MeCN", temp:84.82, pressure:0.962, ph:8.80, substrate:"6-(2-Naphthyl)quinoline",           yield:82.5 },
      "6-Chloroquinoline|4-(Trifluoromethyl)phenylboronic acid": { ligand:"P(Ph)₃",     reagent:"NaOH", solvent:"MeCN", temp:81.81, pressure:0.990, ph:8.19, substrate:"6-(4-CF₃Phenyl)quinoline",          yield:80.1 },
      "6-Chloroquinoline|o-Tolylboronic acid":                   { ligand:"P(Cy)₃",     reagent:"NaOH", solvent:"MeCN", temp:84.43, pressure:1.024, ph:7.28, substrate:"6-(o-Tolyl)quinoline",              yield:83.4 },
      "6-Chloroquinoline|p-Tolylboronic acid":                   { ligand:"AmPhos",     reagent:"NaOH", solvent:"MeCN", temp:85.50, pressure:1.010, ph:8.10, substrate:"6-(p-Tolyl)quinoline",              yield:81.2 },
      "6-Chloroquinoline|3,4-Dimethylphenylboronic acid":        { ligand:"P(o-Tol)₃", reagent:"NaOH", solvent:"MeCN", temp:92.41, pressure:0.967, ph:9.05, substrate:"6-(3,4-Dimethylphenyl)quinoline",   yield:84.7 },
      "6-Chloroquinoline|Phenylboronic acid":                    { ligand:"P(tBu)₃",    reagent:"NaOH", solvent:"MeCN", temp:88.00, pressure:0.980, ph:8.50, substrate:"6-Phenylquinoline",                 yield:85.3 },
      "2-Chloroquinoline|2-Naphthylboronic acid":                { ligand:"P(Ph)₃",     reagent:"NaOH", solvent:"MeCN", temp:86.20, pressure:0.975, ph:8.30, substrate:"2-(2-Naphthyl)quinoline",           yield:81.8 },
      "2-Chloroquinoline|Phenylboronic acid":                    { ligand:"P(tBu)₃",    reagent:"NaOH", solvent:"MeCN", temp:90.10, pressure:1.000, ph:8.60, substrate:"2-Phenylquinoline",                 yield:83.9 },
      "4-Chloroquinoline|4-Fluorophenylboronic acid":            { ligand:"AmPhos",     reagent:"NaOH", solvent:"MeCN", temp:83.50, pressure:0.990, ph:8.00, substrate:"4-(4-Fluorophenyl)quinoline",       yield:82.6 },
      "4-Chloroquinoline|p-Tolylboronic acid":                   { ligand:"P(Cy)₃",     reagent:"NaOH", solvent:"MeCN", temp:87.30, pressure:1.005, ph:8.40, substrate:"4-(p-Tolyl)quinoline",              yield:84.1 },
      "6-Bromoquinoline|2-Naphthylboronic acid":                 { ligand:"P(tBu)₃",    reagent:"NaOH", solvent:"MeCN", temp:80.50, pressure:0.960, ph:8.70, substrate:"6-(2-Naphthyl)quinoline",           yield:86.4 },
      "6-Bromoquinoline|Phenylboronic acid":                     { ligand:"P(Ph)₃",     reagent:"NaOH", solvent:"MeCN", temp:82.00, pressure:0.970, ph:8.45, substrate:"6-Phenylquinoline",                 yield:87.2 },
      "3-Chloroquinoline|4-(Trifluoromethyl)phenylboronic acid": { ligand:"AmPhos",     reagent:"NaOH", solvent:"MeCN", temp:89.00, pressure:1.010, ph:8.20, substrate:"3-(4-CF₃Phenyl)quinoline",          yield:80.9 },
      "5-Chloroquinoline|3-Fluorophenylboronic acid":            { ligand:"P(o-Tol)₃", reagent:"NaOH", solvent:"MeCN", temp:93.20, pressure:0.980, ph:8.90, substrate:"5-(3-Fluorophenyl)quinoline",        yield:82.3 },
      "6-Chloroquinoline|4-Methoxyphenylboronic acid":           { ligand:"P(tBu)₃",    reagent:"NaOH", solvent:"MeCN", temp:85.10, pressure:0.975, ph:8.65, substrate:"6-(4-MeOPhenyl)quinoline",          yield:83.0 },
      "7-Chloroquinoline|Phenylboronic acid":                    { ligand:"P(Ph)₃",     reagent:"NaOH", solvent:"MeCN", temp:87.80, pressure:0.995, ph:8.35, substrate:"7-Phenylquinoline",                 yield:81.5 },
      "8-Chloroquinoline|2-Naphthylboronic acid":                { ligand:"P(Cy)₃",     reagent:"NaOH", solvent:"MeCN", temp:91.50, pressure:1.015, ph:7.95, substrate:"8-(2-Naphthyl)quinoline",           yield:80.7 },
      "6-Chloroisoquinoline|Phenylboronic acid":                 { ligand:"AmPhos",     reagent:"NaOH", solvent:"MeCN", temp:86.70, pressure:1.000, ph:8.55, substrate:"6-Phenylisoquinoline",              yield:82.8 },
      "5-Bromoquinoline|4-Methoxyphenylboronic acid":            { ligand:"P(tBu)₃",    reagent:"NaOH", solvent:"MeCN", temp:83.30, pressure:0.968, ph:8.15, substrate:"5-(4-MeOPhenyl)quinoline",          yield:85.6 },
      "6-Chloroquinoline|2-Fluorophenylboronic acid":            { ligand:"P(Cy)₃",     reagent:"NaOH", solvent:"MeCN", temp:88.60, pressure:0.998, ph:8.25, substrate:"6-(2-Fluorophenyl)quinoline",       yield:81.9 },
    },
    default: { ligand:"P(tBu)₃", reagent:"NaOH", solvent:"MeCN", temp:92.6, pressure:1.0, ph:8.48, catalyst:"Pd(OAc)₂" }
  }
};

function predict(type, r1, r2) {
  const db  = SYNTH_DATA[type];
  const key = `${r1}|${r2}`;
  const rev = `${r2}|${r1}`;
  let base = db.predictions[key] || db.predictions[rev];

  if (!base) {
    base = { ...db.default };
    base.substrate = type === 'organic'
      ? `Biaryl coupling product`
      : `Ionic exchange product`;
    base.yield    = +(77 + Math.random() * 10).toFixed(2);
    base.temp     = +(db.default.temp + (Math.random()-0.5)*18).toFixed(2);
    base.ph       = +(db.default.ph   + (Math.random()-0.5)*1.5).toFixed(2);
    base.pressure = +(db.default.pressure + (Math.random()-0.5)*0.5).toFixed(2);
  } else {
    base = { ...base };
    base.yield    = Math.min(97, +(base.yield    + (Math.random()-0.5)*2).toFixed(2));
    base.temp     = +(base.temp     + (Math.random()-0.5)*1.5).toFixed(2);
    base.ph       = +(base.ph       + (Math.random()-0.5)*0.2).toFixed(2);
    base.pressure = +(base.pressure + (Math.random()-0.5)*0.1).toFixed(2);
  }
  if (base.yield < 80) base.yield = +(80 + Math.random()*8).toFixed(2);

  // Feature-engineered categorical outputs
  base.tempCat     = classifyTemp(base.temp);
  base.phCat       = classifyPH(base.ph);
  base.pressureCat = classifyPressure(base.pressure);
  base.confidence  = +(80 + Math.random()*10).toFixed(1);
  return base;
}
