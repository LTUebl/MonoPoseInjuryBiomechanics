/**
 * @fileoverview Biomechanical Injury Mechanism & PTOA Scoring Engine (`injury-engine.js`)
 *
 * Implements Dr. Eric G. Meyer's laboratory failure thresholds, Button/Wei/Meyer/Haut (2013)
 * ankle transfer equations, Villwock/Kent/Hershman shoe-surface traction benchmarks,
 * anatomical risk multipliers (PTS, MTD, ACL CSA), 6-zone tibial plateau PTOA & FEA Tresca
 * failure mapping, and core OpenLESS jump-landing screening per `MASTER_SPECS.md`.
 *
 * Zero external dependencies.
 */

const GRAVITY_MPS2 = 9.80665;

/**
 * Playing surface rotational traction & epidemiologic constants from `MASTER_SPECS.md`
 * (Villwock et al. 2009 AJSM / Infills & Fibers, Kent et al. 2021 BEAST, Hershman et al. 2012 NFL).
 */
export const SURFACES = Object.freeze({
  fieldturf: Object.freeze({
    id: 'fieldturf',
    label: 'FieldTurf (Infill Synthetic Turf)',
    peakTorqueNm: 118.3,
    rotStiffNmDeg: 3.6,
    divotCapNm: null,
    divots: false,
    nflAclIdr: 1.67,
    nflHighAnkleIdr: 1.31,
    notes: 'Villwock 2009: 118.3±15.2 N·m (~3× knee 41 N·m limit); non-divoting (1/19, Jastifer 2017); Hershman 2012 NFL ACL +67%, High Ankle +31%.',
  }),
  astroplay: Object.freeze({
    id: 'astroplay',
    label: 'AstroPlay (Synthetic Turf)',
    peakTorqueNm: 111.8,
    rotStiffNmDeg: 3.5,
    divotCapNm: null,
    divots: false,
    nflAclIdr: 1.55,
    nflHighAnkleIdr: 1.31,
    notes: 'Villwock 2009: 111.8±14.5 N·m (3.5±1.3 N·m/deg); Mack 2019 noncontact synthetic turf knee IRR 1.55, ankle IRR 1.83.',
  }),
  natural_grass_sand: Object.freeze({
    id: 'natural_grass_sand',
    label: 'Natural Grass (Sand-Based)',
    peakTorqueNm: 95.9,
    rotStiffNmDeg: 2.2,
    divotCapNm: 144.8,
    divots: true,
    nflAclIdr: 1.0,
    nflHighAnkleIdr: 1.0,
    notes: 'Villwock 2009: 95.9±18.0 N·m (2.2±0.8 N·m/deg); Kent 2021 BEAST Bermuda grass divot cap 144.8 N·m (<173.1 N·m).',
  }),
  natural_grass_native: Object.freeze({
    id: 'natural_grass_native',
    label: 'Natural Grass (Native Soil)',
    peakTorqueNm: 83.1,
    rotStiffNmDeg: 2.2,
    divotCapNm: 126.3,
    divots: true,
    nflAclIdr: 1.0,
    nflHighAnkleIdr: 1.0,
    notes: 'Villwock 2009: 83.1±12.3 N·m (2.2±0.9 N·m/deg); Kent 2021 Kentucky Bluegrass divot cap 126.3 N·m; reference baseline IDR = 1.00.',
  }),
  turf_nylon_root: Object.freeze({
    id: 'turf_nylon_root',
    label: 'Synthetic Turf (Mono PE + Nylon Root Zone)',
    peakTorqueNm: 93.9,
    rotStiffNmDeg: 2.7,
    divotCapNm: null,
    divots: false,
    nflAclIdr: 1.15,
    nflHighAnkleIdr: 1.10,
    notes: 'Villwock 2009 Infills/Fibers (III-B Ambient SBR + Nylon Root): 93.9 N·m (< sand grass 95.9 N·m benchmark, p<0.001).',
  }),
  hardwood_court: Object.freeze({
    id: 'hardwood_court',
    label: 'Hardwood Court (Basketball / Indoor)',
    peakTorqueNm: 98.0,
    rotStiffNmDeg: 3.0,
    divotCapNm: null,
    divots: false,
    nflAclIdr: 1.0,
    nflHighAnkleIdr: 1.0,
    notes: 'Indoor court surface: high dry rubber-wood friction during cutting/jump stops without cleat interlock.',
  }),
  gymnastics_mat: Object.freeze({
    id: 'gymnastics_mat',
    label: 'Gymnastics Landing Mat (20 cm Foam Pad)',
    peakTorqueNm: 52.0,
    rotStiffNmDeg: 1.4,
    divotCapNm: null,
    divots: false,
    nflAclIdr: 0.75,
    nflHighAnkleIdr: 0.55,
    notes: 'Dual-density FIG landing mat: high vertical foam damping and low rotational skin-fabric torque (~52 N·m) compared to cleated turf; knee flexion impulse still dominates ACL tension.',
  }),
});

/**
 * Footwear / ankle taping rotational constraint stiffness presets (N·m/deg)
 * from Button, Wei, Meyer & Haut (2013) & `11_BiomechanicalModeling.pptx`.
 */
export const SHOE_STIFFNESS_PRESETS = Object.freeze({
  barefoot: Object.freeze({
    id: 'barefoot',
    label: 'Barefoot / Unconstrained (2.0 N·m/deg)',
    stiffNmDeg: 2.0,
    category: 'barefoot',
  }),
  powerflex: Object.freeze({
    id: 'powerflex',
    label: 'Powerflex Tape (13.5 N·m/deg)',
    stiffNmDeg: 13.5,
    category: 'tape',
  }),
  flexible_cleat: Object.freeze({
    id: 'flexible_cleat',
    label: 'Flexible Cleat / Shoe (21.5 N·m/deg)',
    stiffNmDeg: 21.5,
    category: 'shoe',
  }),
  sher_light: Object.freeze({
    id: 'sher_light',
    label: 'Sher-Light Tape (22.6 N·m/deg)',
    stiffNmDeg: 22.6,
    category: 'tape',
  }),
  elastikon: Object.freeze({
    id: 'elastikon',
    label: 'Elastikon Tape (25.7 N·m/deg)',
    stiffNmDeg: 25.7,
    category: 'tape',
  }),
  hybrid_cleat: Object.freeze({
    id: 'hybrid_cleat',
    label: 'Mid-Stiff / Braced Cleat (35.0 N·m/deg)',
    stiffNmDeg: 35.0,
    category: 'shoe',
  }),
  rigid_cleat: Object.freeze({
    id: 'rigid_cleat',
    label: 'Rigid / Flyposite Cleat (50.0 N·m/deg)',
    stiffNmDeg: 50.0,
    category: 'shoe',
  }),
});

/**
 * FEA Tresca failure limits (MPa) from `MeyerDissertation2009.pdf` Ch. 7 & `4_PosttraumaticArthritis.pptx`.
 */
export const FEA_TRESCA_LIMITS_MPA = Object.freeze({
  calcifiedCartilage: 4.0,
  articularCartilage: 5.5,
  trabecularBone: 15.0,
  subchondralBoneLat: 30.5,
  subchondralBoneMed: 34.5,
  acuteChondrocyteDeath: 25.0,
});

function clamp(v, lo = 0, hi = 100) {
  return Math.max(lo, Math.min(hi, v));
}

function resolveSurface(surface) {
  if (surface && typeof surface === 'object' && Number.isFinite(surface.peakTorqueNm)) {
    return surface;
  }
  return SURFACES[surface] || SURFACES.fieldturf;
}

function resolveShoeStiff(shoeStiff) {
  if (Number.isFinite(shoeStiff)) return Math.max(2, Math.min(80, shoeStiff));
  if (typeof shoeStiff === 'string' && SHOE_STIFFNESS_PRESETS[shoeStiff]) {
    return SHOE_STIFFNESS_PRESETS[shoeStiff].stiffNmDeg;
  }
  if (shoeStiff && typeof shoeStiff === 'object' && Number.isFinite(shoeStiff.stiffNmDeg)) {
    return shoeStiff.stiffNmDeg;
  }
  return SHOE_STIFFNESS_PRESETS.flexible_cleat.stiffNmDeg;
}

/**
 * Button, Wei, Meyer & Haut (2013) game-film ankle-joint transfer equations
 * (`Keith_Button_Ankle_Work.pdf`, Slides 63–84; `MASTER_SPECS.md` §2.3).
 *
 * Maps externally observable tibia-to-floor/shoe rotations (`TI_dorsi`, `TI_rot`,
 * `TI_ever` in degrees) and footwear/taping constraint stiffness (`stiffNmDeg` in
 * `N·m/deg`) to internal talocrural ankle joint motion (`AJ_dorsi`, `AJ_rot`, `AJ_ever`).
 *
 * @param {number} tiDorsi Externally observed ankle dorsiflexion (`+` DF, deg).
 * @param {number} tiRot Externally observed external foot rotation rel. tibia (`+` ER, deg).
 * @param {number} tiEver Externally observed hindfoot eversion (`+` eversion, deg).
 * @param {number} stiffNmDeg Footwear or tape rotational stiffness (`N·m/deg`).
 * @returns {{ ajDorsi: number, ajRot: number, ajEver: number }}
 */
export function computeButtonAnkleTransfer(tiDorsi, tiRot, tiEver, stiffNmDeg) {
  const d = Number.isFinite(tiDorsi) ? tiDorsi : 0;
  const r = Number.isFinite(tiRot) ? tiRot : 0;
  const e = Number.isFinite(tiEver) ? tiEver : 0;
  const s = Number.isFinite(stiffNmDeg) ? stiffNmDeg : 21.5;

  const ajDorsi = 0.0343 + 0.6794 * d;
  const ajRot = 0.29551 + 0.6804 * r + s * (0.0089 * r - 0.0099);
  const ajEver =
    0.11525 +
    0.4209 * e +
    0.08371 * r -
    s * (0.0024 * r + 0.0007 * s + 0.0002);

  return { ajDorsi, ajRot, ajEver };
}

/**
 * Sweep shoe/tape stiffness across `10..55 N·m/deg` (step `2.5`) using the Button
 * transfer equations to quantify the `ATiFL` (flexible shoe / eversion-permitted)
 * vs. `ADL` / combined `ATiFL + ADL` (stiff shoe / eversion-suppressed) risk crossover.
 *
 * @param {number} tiDorsi
 * @param {number} tiRot
 * @param {number} tiEver
 * @returns {{
 *   stiffNmDeg: number[],
 *   ajDorsi: number[],
 *   ajRot: number[],
 *   ajEver: number[],
 *   atflRiskIndex: number[],
 *   adlRiskIndex: number[],
 *   points: Array<{stiffNmDeg: number, ajDorsi: number, ajRot: number, ajEver: number, atflRiskIndex: number, adlRiskIndex: number}>
 * }}
 */
export function computeStiffnessSweep(tiDorsi, tiRot, tiEver) {
  const stiffNmDeg = [];
  const ajDorsiArr = [];
  const ajRotArr = [];
  const ajEverArr = [];
  const atflRiskIndex = [];
  const adlRiskIndex = [];
  const points = [];

  for (let stiff = 10; stiff <= 55 + 1e-6; stiff += 2.5) {
    const { ajDorsi, ajRot, ajEver } = computeButtonAnkleTransfer(tiDorsi, tiRot, tiEver, stiff);

    // ATiFL risk (A1): requires substantial external talus rotation + unlocked eversion (Wei/Meyer 5.6–6.7 deg)
    const rotTerm = clamp((Math.max(0, ajRot) / 18) * 65, 0, 75);
    const everUnlockTerm = clamp((Math.max(0, ajEver) / 6.0) * 35, 0, 35);
    const flexWindowBonus = stiff <= 28 ? 10 : Math.max(0, 10 - (stiff - 28) * 0.45);
    const atflRisk = clamp(rotTerm * 0.72 + everUnlockTerm + flexWindowBonus);

    // ADL / Complex ATiFL+ADL risk (A2): driven by amplified AJ_rot + suppressed AJ_ever (<2 deg) at high stiffness
    const amplifiedRotTerm = clamp((Math.max(0, ajRot) / 20) * 60, 0, 70);
    const everSuppressionTerm = clamp(((2.5 - ajEver) / 2.5) * 28, 0, 32);
    const stiffAmplifier = clamp(((stiff - 25) / 25) * 22, 0, 22);
    const adlRisk = clamp(amplifiedRotTerm * 0.75 + everSuppressionTerm + stiffAmplifier);

    stiffNmDeg.push(stiff);
    ajDorsiArr.push(ajDorsi);
    ajRotArr.push(ajRot);
    ajEverArr.push(ajEver);
    atflRiskIndex.push(atflRisk);
    adlRiskIndex.push(adlRisk);
    points.push({
      stiffNmDeg: stiff,
      ajDorsi,
      ajRot,
      ajEver,
      atflRiskIndex: atflRisk,
      adlRiskIndex: adlRisk,
    });
  }

  return {
    stiffNmDeg,
    ajDorsi: ajDorsiArr,
    ajRot: ajRotArr,
    ajEver: ajEverArr,
    atflRiskIndex,
    adlRiskIndex,
    points,
  };
}

/**
 * Evaluate knee (`K1`..`K5`) and ankle (`A1`..`A3`) injury mechanisms, anatomical
 * risk multipliers, 6-zone tibial plateau PTOA & FEA Tresca exceedances, and
 * OpenLESS jump-landing error items.
 *
 * @param {ReturnType<import('./pose-pipeline.js').computeBiomechanicalKinematics>} kinematics
 * @param {Object|null} [physics=null] Optional external kinetic estimates.
 * @param {Object} [params]
 * @param {number} [params.massKg=80]
 * @param {number} [params.heightM=1.80]
 * @param {'left'|'right'} [params.injuredSide='right']
 * @param {string|Object} [params.surface='fieldturf']
 * @param {number|string} [params.shoeStiff=21.5]
 * @param {boolean} [params.preEvertedAnkle=false]
 * @param {number} [params.ptsDeg=9.0] Posterior tibial slope (deg, baseline 9°).
 * @param {number} [params.mtdMm=2.0] Medial tibial plateau depth (mm, F 1.6 vs M 2.5).
 * @param {number} [params.aclCsaMm2=32.0] Minimum ACL cross-sectional area (mm², F 24.2 vs M 39.6).
 * @param {boolean} [params.directContact=false] Direct opponent blow to lower limb at/before IC.
 */
export function evaluateInjuryMechanisms(kinematics, physics = null, params = {}) {
  const p = {
    massKg: 80,
    heightM: 1.80,
    injuredSide: kinematics?.config?.injuredSide || 'right',
    surface: 'fieldturf',
    shoeStiff: 21.5,
    preEvertedAnkle: false,
    ptsDeg: 9.0,
    mtdMm: 2.0,
    aclCsaMm2: 32.0,
    directContact: false,
    ...params,
  };

  const surface = resolveSurface(p.surface);
  const stiffNmDeg = resolveShoeStiff(p.shoeStiff);
  const sum = kinematics?.summary || {};
  const events = kinematics?.events || {};
  const bodyWeightN = p.massKg * GRAVITY_MPS2;

  const kneeFlexIc = sum.kneeFlexAtIc ?? 22;
  const minKneeFlex = sum.minKneeFlexPost ?? kneeFlexIc;
  const kneeFlexDispP2 = sum.kneeFlexDispP2 ?? 10;
  const kneeFlexDispTotal = sum.kneeFlexDispTotal ?? 30;
  const maxKneeFlexPost = sum.maxKneeFlexPost ?? (kneeFlexIc + kneeFlexDispTotal);
  const isBilateral = Boolean(sum.isBilateralLanding ?? events.isBilateralLanding);
  const isBarefoot = stiffNmDeg <= 6.0;
  const isSoftMat = surface.peakTorqueNm <= 65.0;
  const valgusIc = sum.kneeValgusAtIc ?? 4;
  const deltaValgusP2 = sum.deltaValgusP2 ?? 3;
  const deltaValgusP3 = sum.deltaValgusP3 ?? 10;
  const peakValgus = sum.peakValgusOverall ?? valgusIc + deltaValgusP3;
  const trunkIc = sum.trunkInclinationAtIc ?? 5;
  const latTrunkIc = sum.lateralTrunkLeanAtIc ?? 4;
  const ankleDfIc = sum.ankleDfAtIc ?? -15;
  const comBosNorm = sum.comBosNormAtIc ?? 1.0;
  const heelStrike = Boolean(sum.heelStrikeAtIc ?? events.heelStrikeAtIc);
  const tiRotExcursion = Math.max(0, sum.maxFootExtRotExcursion ?? 12);
  const tiRotAtIc = Math.abs(sum.footExtRotAtIc ?? 10);
  // Require dynamic post-IC external rotation OR >22 deg excess static ER so normal athletic toe-out does not mimic A1/A2
  const tiRotDynamic = Math.max(tiRotExcursion, Math.max(0, tiRotAtIc - 22));
  const tiRotObs = Math.max(tiRotDynamic, tiRotExcursion);
  const tiEverMax = sum.maxEversionPost ?? (p.preEvertedAnkle ? 18 : 4);
  const tiInvMax = sum.maxInversionPost ?? 5;
  const invVelDegS = sum.peakInversionVelDegS ?? 60;

  const arrMaxAbs = (arr) => (Array.isArray(arr) && arr.length ? Math.max(...arr.map((v) => Math.abs(v || 0))) : null);
  const arrMaxPos = (arr) => (Array.isArray(arr) && arr.length ? Math.max(...arr.map((v) => Number(v) || 0)) : null);

  // -------------------------------------------------------------------------
  // 1. Anatomy Sensitivity Multipliers (PTS, MTD, ACL CSA)
  // -------------------------------------------------------------------------
  const ptsDeg = Number.isFinite(p.ptsDeg) ? p.ptsDeg : 9.0;
  const mtdMm = Number.isFinite(p.mtdMm) ? p.mtdMm : 2.0;
  const aclCsaMm2 = Number.isFinite(p.aclCsaMm2) ? Math.max(10, p.aclCsaMm2) : 32.0;

  const deltaPtsDeg = ptsDeg - 9.0;
  const shelburneGaitForceDeltaN = 16.0 * deltaPtsDeg; // +16 N / +1 deg PTS
  const marouanePtsForceMult = Math.pow(1.75, deltaPtsDeg / 5.0); // +75% per +5 deg, ~ -44% per -5 deg
  const mtdOddsMult = Math.pow(3.0, 2.0 - mtdMm); // 1 mm shallower MTD triples ACL injury odds (Hashemi 2010)
  const csaStrainMult = 32.0 / aclCsaMm2; // Lipps 2012 (F 24.2 vs M 39.6 mm², R²=0.59 w/ LTS)
  const compositeAnatomyMult = marouanePtsForceMult * Math.pow(mtdOddsMult, 0.35) * Math.pow(csaStrainMult, 0.75);

  const anatomy = {
    ptsDeg,
    baselinePtsDeg: 9.0,
    deltaPtsDeg,
    shelburneGaitForceDeltaN,
    marouanePtsForceMult,
    mtdMm,
    baselineMtdMm: 2.0,
    mtdOddsMult,
    aclCsaMm2,
    baselineAclCsaMm2: 32.0,
    csaStrainMult,
    compositeMultiplier: compositeAnatomyMult,
    tier:
      compositeAnatomyMult >= 1.8
        ? 'High Morphological Risk'
        : compositeAnatomyMult >= 1.25
        ? 'Elevated Morphological Risk'
        : compositeAnatomyMult >= 0.85
        ? 'Baseline Morphological Risk'
        : 'Protective Morphological Profile',
    notes: [
      `PTS ${ptsDeg.toFixed(1)}° vs 9.0° baseline: ${shelburneGaitForceDeltaN >= 0 ? '+' : ''}${shelburneGaitForceDeltaN.toFixed(0)} N gait ACL force (Shelburne 2011); ${marouanePtsForceMult.toFixed(2)}× force scaling (Marouane 2014 +75% per +5°).`,
      `MTD ${mtdMm.toFixed(1)} mm (F 1.6 vs M 2.5 mm): ${mtdOddsMult.toFixed(2)}× ACL odds (Hashemi 2010: 1 mm↓ → 3× odds; Kiapour β=-2.24 ITR→valgus).`,
      `ACL CSA ${aclCsaMm2.toFixed(1)} mm² (F 24.2 vs M 39.6 mm²): ${csaStrainMult.toFixed(2)}× stress/strain ratio (Lipps 2012 R²=0.59).`,
    ],
  };

  // -------------------------------------------------------------------------
  // 2. Kinetic Benchmarks / Surrogate Integration (from `physics` or kinematics)
  // -------------------------------------------------------------------------
  // Shimokochi 2012 URL (5.3 BW @ 36 ms, trunk +14.1°) vs LFL (3.9 BW @ 66 ms, trunk -1.0°)
  const urlBlend = clamp((trunkIc + 1.0) / 15.0, 0, 1);
  const physPeakVgrfBw = physics?.peakVgrfBw ?? arrMaxPos(physics?.vGRF_BW);
  const physPeakTfcKn = physics?.peakTfcKn ?? arrMaxPos(physics?.tfCompression_kN);
  const physPeakKamNm = physics?.peakKamNm ?? arrMaxAbs(physics?.extKAM_Nm);
  const physPeakItrNm = physics?.peakItrNm ?? arrMaxAbs(physics?.itr_Nm);
  const physPeakAnkleTorqueNm = physics?.ankleTorqueNm ?? arrMaxAbs(physics?.ankleErTorque_Nm);

  const estVgrfBw =
    physPeakVgrfBw ??
    3.9 +
      1.4 * urlBlend +
      (heelStrike ? 0.35 : 0) +
      (kneeFlexIc < 30 ? 0.25 : 0) +
      (comBosNorm >= 1.2 ? 0.2 : 0);
  const estVgrfN = physics?.peakVgrfN ?? estVgrfBw * bodyWeightN;
  const estTfcKn =
    physPeakTfcKn ??
    ((estVgrfN * (1.15 + 0.15 * clamp((30 - kneeFlexIc) / 20, 0, 1))) / 1000) *
      clamp(marouanePtsForceMult, 0.75, 1.45);

  // Myer 2011 KAM surrogate (>21.74 N·m clinic / >25.25 N·m lab; >48 N·m Quatman MCL overtake)
  const estKamNm =
    physPeakKamNm ??
    (Math.max(0, valgusIc) * 1.4 + Math.max(0, deltaValgusP2) * 2.4 + Math.max(0, deltaValgusP3) * 0.85) *
      (p.massKg / 70);

  // Internal Tibial Torsion (ITT) / Rotational Traction surrogate (41 N·m 50% knee threshold)
  const rotEngagement = clamp((tiRotExcursion + 0.3 * Math.max(0, 35 - kneeFlexIc)) / 35, 0.15, 1.0);
  const estItrNm = physPeakItrNm ?? surface.peakTorqueNm * 0.45 * rotEngagement;
  const estAnkleTorqueNm =
    physPeakAnkleTorqueNm ?? surface.peakTorqueNm * clamp((tiRotDynamic + 0.2 * tiRotExcursion) / 40, 0.12, 1.05);

  // Button, Wei, Meyer & Haut (2013) Ankle Transfer (clamp TI inputs to valid 15–20 deg game-film regime or report extrapolated)
  const tiDorsiForBtn = clamp(ankleDfIc, -15, 25);
  const tiRotForBtn = clamp(tiRotObs, 0, 45);
  const tiEverForBtn = p.preEvertedAnkle ? Math.max(15, tiEverMax) : tiEverMax;
  const buttonTransfer = computeButtonAnkleTransfer(tiDorsiForBtn, tiRotForBtn, tiEverForBtn, stiffNmDeg);

  // -------------------------------------------------------------------------
  // 3. Score Knee Mechanisms (K1..K5) on 0–100 Scale
  // -------------------------------------------------------------------------
  const k1Reasons = [];
  let k1Score = 0;
  // TFC load vs 6.0 kN isolated / 3.7 kN combined (p=0.03)
  const tfcRatio = estTfcKn / 6.0;
  const tfcCombRatio = estTfcKn / 3.7;
  k1Score += clamp(tfcCombRatio * 24, 0, 28);
  k1Reasons.push(
    `Estimated TFC ${estTfcKn.toFixed(2)} kN (${estVgrfBw.toFixed(1)} BW) vs Meyer 6.0 kN isolated / 3.7 kN combined VB threshold (p=0.03).`
  );

  if (trunkIc > 10) {
    k1Score += 22;
    k1Reasons.push(`Upright/posterior trunk inclination (+${trunkIc.toFixed(1)}° > +10° URL benchmark: 5.3 BW @ 36 ms, +56% extensor moment).`);
  } else if (trunkIc > 0) {
    k1Score += 12;
    k1Reasons.push(`Neutral-upright trunk (+${trunkIc.toFixed(1)}°, partial URL profile vs -1° LFL).`);
  } else {
    k1Reasons.push(`Forward trunk lean (${trunkIc.toFixed(1)}° LFL) mitigates peak axial URL shock.`);
  }

  if (heelStrike) {
    k1Score += 18;
    k1Reasons.push('Heel/flatfoot strike at IC (y_heel ≥ y_toe; Boden 2009 / Shimokochi URL shock transmission).');
  }
  if (kneeFlexIc >= 0 && kneeFlexIc < 30) {
    k1Score += clamp(((30 - kneeFlexIc) / 20) * 18, 6, 18);
    k1Reasons.push(`Shallow knee flexion at IC (${kneeFlexIc.toFixed(1)}° < 30°; high patellar-tendon anterior shear).`);
  }
  if (comBosNorm >= 1.2) {
    k1Score += clamp(((comBosNorm - 1.0) / 0.5) * 16, 8, 16);
    k1Reasons.push(`Extended base-of-support offset COM_BOS/L_femur = ${comBosNorm.toFixed(2)} (≥1.2; Carlson/Sheehan: 1.5 ACL vs 0.7 control).`);
  }
  if (kneeFlexDispP2 < 12) {
    k1Score += 6;
    k1Reasons.push(`Stiff P2 flexion arrest (Δ${kneeFlexDispP2.toFixed(1)}° in 0–50 ms).`);
  }
  if (minKneeFlex < -5 && kneeFlexIc >= 15) k1Score *= 0.72;
  else if (minKneeFlex < -5) k1Score *= 0.88;
  if (p.directContact) k1Score *= 0.55;
  k1Score = clamp(Math.round(k1Score));

  // K2: ITT & Turf Rotational Traction
  const k2Reasons = [];
  let k2Score = 0;
  const ittRatio = estItrNm / 41.0;
  k2Score += clamp(ittRatio * 34, 0, 38);
  k2Reasons.push(
    `Estimated ITT ${estItrNm.toFixed(1)} N·m vs Meyer 41 N·m 50% knee threshold; ${surface.label} peak ${surface.peakTorqueNm} N·m (FieldTurf 118.3 N·m, NFL ACL IDR ${surface.nflAclIdr}).`
  );
  if (tiRotExcursion >= 8) {
    k2Score += clamp((tiRotExcursion / 25) * 28, 8, 28);
    k2Reasons.push(`Planted-foot/shank rotational excursion ΔTI_rot = ${tiRotExcursion.toFixed(1)}° driving internal tibial torque.`);
  }
  if (surface.peakTorqueNm >= 105) {
    k2Score += 18;
    k2Reasons.push(`High non-divoting synthetic turf rotational traction (${surface.peakTorqueNm} N·m > grass 83–96 N·m).`);
  } else if (!surface.divots) {
    k2Score += 8;
  }
  if (kneeFlexIc >= 0 && kneeFlexIc < 35) {
    k2Score += 10;
    k2Reasons.push(`Low-flexion plant (${kneeFlexIc.toFixed(1)}° < 35°) maximizes Kiapour unidirectional ITR→valgus coupling.`);
  }
  if (deltaValgusP3 > 6 && tiRotExcursion >= 8) {
    k2Score += 8;
    k2Reasons.push(`Coupled post-IC valgus (+${deltaValgusP3.toFixed(1)}°) consistent with Kiapour ITR→valgus coupling (+7.4° coupled valgus).`);
  }
  if (p.directContact) k2Score *= 0.65;
  k2Score = clamp(Math.round(k2Score));

  // K3: Multiplanar Valgus + P2 Causal vs P3 Post-Rupture Secondary Collapse Flag
  const k3Reasons = [];
  let k3Score = 0;
  const isP3SecondaryCollapse = deltaValgusP2 < 6.0 && deltaValgusP3 >= 10.0;
  const valgusTimingPhase =
    deltaValgusP2 >= 6.0
      ? 'P2_CAUSAL_0_50MS'
      : isP3SecondaryCollapse
      ? 'P3_POST_RUPTURE_SECONDARY'
      : 'MINIMAL_VALGUS';

  if (estKamNm >= 25.25) {
    k3Score += 28;
    k3Reasons.push(`Estimated KAM ${estKamNm.toFixed(1)} N·m exceeds Myer 2011 lab high-risk cutoff (>25.25 N·m) and clinic nomogram (>21.74 N·m).`);
  } else if (estKamNm >= 21.74) {
    k3Score += 20;
    k3Reasons.push(`Estimated KAM ${estKamNm.toFixed(1)} N·m exceeds Myer 2011 2D clinic nomogram (>21.74 N·m).`);
  } else {
    k3Score += clamp((estKamNm / 21.74) * 14, 0, 14);
    k3Reasons.push(`Estimated KAM ${estKamNm.toFixed(1)} N·m below Myer 2011 21.74 N·m cutoff.`);
  }

  if (estKamNm > 48.0) {
    k3Score += 10;
    k3Reasons.push(`KAM > 48 N·m crosses Quatman 2013 FEA boundary where MCL strain rate overtakes ACL (combined ACL+MCL risk).`);
  }

  // Combined TFC + VB 3.7 kN reduction (p=0.03)
  if (estTfcKn >= 3.7 && peakValgus >= 8) {
    k3Score += 18;
    k3Reasons.push(`Combined axial TFC (${estTfcKn.toFixed(2)} kN ≥ 3.7 kN) + valgus (+${peakValgus.toFixed(1)}°) lowers ACL failure load 38% (p=0.03).`);
  }

  if (valgusTimingPhase === 'P2_CAUSAL_0_50MS') {
    k3Score += clamp((deltaValgusP2 / 14) * 32, 14, 32);
    k3Reasons.push(`P2 CAUSAL (0–50 ms): rapid early valgus gain +${deltaValgusP2.toFixed(1)}° inside the 50 ms rupture window.`);
  } else if (valgusTimingPhase === 'P3_POST_RUPTURE_SECONDARY') {
    k3Score += clamp((deltaValgusP3 / 35) * 18, 6, 18);
    k3Reasons.push(
      `P3 SECONDARY COLLAPSE (>50 ms): minimal P2 valgus (+${deltaValgusP2.toFixed(1)}°) followed by +${deltaValgusP3.toFixed(1)}° late buckle — per Meyer Dissertation Ch. 2/6 & Boden 2009, post-rupture valgus is a secondary consequence rather than isolated causal etiology.`
    );
  }
  if (Math.abs(latTrunkIc) >= 8) {
    k3Score += 8;
    k3Reasons.push(`Ipsilateral/lateral trunk lean (${latTrunkIc.toFixed(1)}°) shifts GRF vector laterally to elevate KAM.`);
  }
  if (p.directContact) k3Score = Math.max(k3Score, 45);
  k3Score = clamp(Math.round(k3Score));

  // K4: Hyperextension (< 0° toward -34°)
  const k4Reasons = [];
  let k4Score = 0;
  if (minKneeFlex < 0) {
    const heMag = -minKneeFlex;
    k4Score = clamp(Math.round(35 + (heMag / 34) * 65));
    k4Reasons.push(
      `Knee hyperextension detected (min ${minKneeFlex.toFixed(1)}° < 0°, toward Meyer Ch. 5 -34±11° @ 108±46 N·m: 83% ACL + 83% PCL + 100% post. capsule).`
    );
  } else if (kneeFlexIc < 8) {
    k4Score = 18;
    k4Reasons.push(`Near-full extension at IC (${kneeFlexIc.toFixed(1)}°) without frank <0° posterior bowing.`);
  } else {
    k4Reasons.push(`No hyperextension observed (min knee angle +${minKneeFlex.toFixed(1)}° > 0°).`);
  }
  if (kinematics?.config?.cameraView === 'frontal') {
    k4Reasons.push('Caveat: Frontal camera view under-detects sagittal hyperextension (Carlson 2016).');
  }

  // K5: Direct External Contact Modifier
  const k5Reasons = [];
  let k5Score = 0;
  if (p.directContact) {
    k5Score = clamp(Math.round(75 + (peakValgus > 12 || minKneeFlex < -5 ? 20 : 10)));
    k5Reasons.push('Direct opponent contact flagged at/prior to IC (19.5% overall ACL; 32.1% football/rugby — forced valgus/HE triad risk).');
  } else {
    k5Score = 0;
    k5Reasons.push('No direct lower-limb contact flagged (noncontact / indirect-contact 80.5% majority pathway).');
  }

  // -------------------------------------------------------------------------
  // 4. Score Ankle Mechanisms (A1..A3) on 0–100 Scale
  // -------------------------------------------------------------------------
  // External foot rotation (TI_rot / AJ_rot) is the primary driver for both A1 & A2
  const erGate = clamp((tiRotDynamic - 5) / 16, 0.08, 1.0);
  const barefootAnkleScale = isBarefoot ? (estAnkleTorqueNm >= 65 ? 0.80 : 0.42) : 1.0;
  const softMatAnkleScale = isSoftMat ? 0.68 : 1.0;

  const a1Reasons = [];
  let a1Score = 0;
  const torque71Ratio = estAnkleTorqueNm / 71.0;
  a1Score += clamp(torque71Ratio * 24, 0, 26) * erGate;
  a1Reasons.push(
    `Estimated ankle ER torque ${estAnkleTorqueNm.toFixed(1)} N·m vs Meyer 71 N·m 50% threshold (${surface.label} High Ankle IDR ${surface.nflHighAnkleIdr}).`
  );
  if (p.preEvertedAnkle || tiEverMax >= 8) {
    a1Score += 28 * Math.max(0.45, erGate);
    a1Reasons.push(
      `Subtalar pre-eversion unlocking (${p.preEvertedAnkle ? '20° flagged' : tiEverMax.toFixed(1) + '° obs'}): shifts talus +3 mm laterally & 27° ER (~10% ATiFL pre-strain).`
    );
  }
  if (!isBarefoot && stiffNmDeg < 30 && buttonTransfer.ajEver >= 3.0) {
    a1Score += 22 * erGate;
    a1Reasons.push(
      `Flexible footwear/taping (${stiffNmDeg.toFixed(1)} N·m/deg) permits AJ_ever = ${buttonTransfer.ajEver.toFixed(1)}° (Wei/Meyer 5.6–6.7° isolated ATiFL window).`
    );
  }
  if (tiRotObs >= 15) {
    a1Score += clamp((tiRotObs / 42) * 20, 6, 20);
    a1Reasons.push(`External foot rotation TI_rot = ${tiRotObs.toFixed(1)}° (AJ_rot = ${buttonTransfer.ajRot.toFixed(1)}°).`);
  }
  if (ankleDfIc >= -5) {
    a1Score += 8 * erGate;
    a1Reasons.push(`Dorsiflexed/neutral ankle plant (${ankleDfIc.toFixed(1)}°) loads distal tibiofibular syndesmosis.`);
  }
  if (isBarefoot || isSoftMat) {
    a1Reasons.push(
      `${isBarefoot ? 'Barefoot unconstrained foot/ankle' : 'Shoe'} on ${surface.label} lowers syndesmotic external-rotation entrapment risk (scale ${(barefootAnkleScale * softMatAnkleScale).toFixed(2)}x).`
    );
  }
  if (tiInvMax >= 25) a1Score *= 0.45;
  a1Score = clamp(Math.round(a1Score * barefootAnkleScale * softMatAnkleScale));

  // A2: Deltoid (ADL) / Complex (ATiFL + ADL / Fibular Fx)
  const a2Reasons = [];
  let a2Score = 0;
  a2Score += clamp(torque71Ratio * 24, 0, 26) * erGate;
  if (!isBarefoot && (stiffNmDeg >= 35 || buttonTransfer.ajEver < 2.0)) {
    a2Score += 32 * erGate;
    a2Reasons.push(
      `Footwear/tape constraint (${stiffNmDeg.toFixed(1)} N·m/deg) suppresses talus eversion (AJ_ever = ${buttonTransfer.ajEver.toFixed(1)}° < 2°, Wei/Meyer 1.2–1.7°) while amplifying AJ_rot (${buttonTransfer.ajRot.toFixed(1)}°).`
    );
  }
  if (!isBarefoot && !p.preEvertedAnkle && Math.abs(tiEverMax) < 8) {
    a2Score += 18 * erGate;
    a2Reasons.push('Neutral subtalar joint lock steers external rotation torque directly into talocrural ADL / fibular spiral fracture.');
  }
  if (tiRotObs >= 20) {
    a2Score += clamp((tiRotObs / 45) * 24, 8, 24);
    a2Reasons.push(`Sustained external foot rotation (${tiRotObs.toFixed(1)}°) approaching potted/taped tolerance (70–78 N·m @ 42–65°).`);
  } else {
    a2Reasons.push(`Low external foot rotation (${tiRotObs.toFixed(1)}° < 20°), limiting rotational ADL/syndesmotic loading.`);
  }
  if (tiInvMax >= 25) a2Score *= 0.45;
  a2Score = clamp(Math.round(a2Score * barefootAnkleScale * softMatAnkleScale));

  // A3: Lateral Supination (ATaFL / CaFL) — Fong 2009 48° inv / 632 deg/s
  const a3Reasons = [];
  let a3Score = 0;
  const isSagittalView =
    kinematics?.config?.cameraView === 'sagittal' || kinematics?.config?.cameraView === 'oblique-sagittal';
  const sideViewA3Atten = isSagittalView ? 0.35 : 1.0;
  if (tiInvMax >= 15) {
    a3Score += clamp((tiInvMax / 48) * 58, 18, 62) * sideViewA3Atten;
    a3Reasons.push(`Peak hindfoot inversion ${tiInvMax.toFixed(1)}° (Fong 2009 ground truth: 15° IC → 48° peak at 0.20 s).`);
  } else {
    a3Reasons.push(`Minimal inversion excursion (${tiInvMax.toFixed(1)}° < 15°).`);
  }
  if (invVelDegS >= 180) {
    a3Score += clamp((invVelDegS / 632) * 38, 12, 38) * sideViewA3Atten;
    a3Reasons.push(`Peak inversion angular velocity ${invVelDegS.toFixed(0)} deg/s (Fong 2009 272–632 deg/s${isSagittalView ? '; attenuated due to sagittal view 3D depth noise' : ''}).`);
  }
  a3Score = clamp(Math.round(a3Score));

  // Protective Soft-Landing Absorption Gate (e.g., PT-retrained symmetrical deep squat on compliant pad)
  const protectiveAbsorption =
    kneeFlexDispTotal >= 24 &&
    maxKneeFlexPost >= 45 &&
    deltaValgusP2 < 6 &&
    deltaValgusP3 < 15 &&
    !p.directContact &&
    minKneeFlex >= -3 &&
    (isBilateral || isSoftMat);

  if (protectiveAbsorption) {
    k1Score = clamp(Math.round(k1Score * 0.42));
    k4Score = clamp(Math.round(k4Score * 0.42));
    k2Score = clamp(Math.round(k2Score * 0.55));
    k3Score = clamp(Math.round(k3Score * 0.55));
    if (isBilateral && isSoftMat) {
      a3Score = clamp(Math.round(a3Score * 0.45));
    }
    const absNote = `Protective deep knee flexion absorption (Δ${kneeFlexDispTotal.toFixed(0)}° -> peak ${maxKneeFlexPost.toFixed(0)}°, ΔValgus P2 ${deltaValgusP2.toFixed(1)}°) on ${isBilateral ? 'bilateral stance' : surface.label} attenuates ACL peak tension.`;
    k1Reasons.push(absNote);
    k3Reasons.push(absNote);
  }

  // -------------------------------------------------------------------------
  // 5. 6-Zone Tibial Plateau PTOA Contact Pressure (MPa) & FEA Tresca Map
  // -------------------------------------------------------------------------
  const wK1 = k1Score;
  const wK2 = k2Score;
  const wK3 = k3Score;
  const wK4 = k4Score;
  const wSum = Math.max(1, wK1 + wK2 + wK3 + wK4);
  const loadScale = clamp(0.75 + 0.30 * (estTfcKn / 6.0), 0.70, 1.30) * (protectiveAbsorption ? 0.72 : 1.0);

  // Mechanism-specific 6-zone pressure templates (MPa) calibrated to MASTER_SPECS §3.6B Table:
  // K1: Med Max 30-34 (Cent/Post), Lat Max 24-33 (Post 77%)
  // K2: Med 25 (Ant/Cent), Lat 16 (Cent), lowest stress (<= Tresca)
  // K3: Med 19, Lat 33 (Cent/Post 4/4 SB cracks)
  // K4: Med 34 (Ant/Cent 67-100%), Lat 24
  const zoneTemplates = {
    medAnt:  { K1: 18, K2: 24, K3: 12, K4: 34 },
    medCent: { K1: 32, K2: 22, K3: 18, K4: 33 },
    medPost: { K1: 34, K2: 14, K3: 19, K4: 20 },
    latAnt:  { K1: 16, K2: 12, K3: 18, K4: 18 },
    latCent: { K1: 28, K2: 16, K3: 33, K4: 24 },
    latPost: { K1: 33, K2: 11, K3: 31, K4: 16 },
  };

  const zones = {};
  const ptoaFlags = [];
  for (const [zoneKey, tpl] of Object.entries(zoneTemplates)) {
    const rawMpa = (wK1 * tpl.K1 + wK2 * tpl.K2 + wK3 * tpl.K3 + wK4 * tpl.K4) / wSum;
    const pressureMpa = Number((rawMpa * loadScale).toFixed(1));
    const isMedial = zoneKey.startsWith('med');
    const sbLimit = isMedial ? FEA_TRESCA_LIMITS_MPA.subchondralBoneMed : FEA_TRESCA_LIMITS_MPA.subchondralBoneLat;
    // Estimate FEA Tresca stress proxy from peak contact pressure (Meyer Dissertation Ch. 7 ratios)
    const acTrescaMpa = Number((pressureMpa * 0.185).toFixed(2));
    const tbTrescaMpa = Number((pressureMpa * 0.52).toFixed(1));
    const sbTrescaMpa = Number((pressureMpa * (isMedial ? 1.08 : 0.98)).toFixed(1));

    const exceedsChondrocyte25 = pressureMpa >= 25.0;
    const exceedsSevere30 = pressureMpa >= 30.0;
    const exceedsAcTresca = acTrescaMpa > FEA_TRESCA_LIMITS_MPA.articularCartilage;
    const exceedsTbTresca = tbTrescaMpa > FEA_TRESCA_LIMITS_MPA.trabecularBone;
    const exceedsSbTresca = sbTrescaMpa > sbLimit;

    if (exceedsChondrocyte25) {
      ptoaFlags.push(`${zoneKey}: ${pressureMpa} MPa (≥25 MPa acute chondrocyte death / microcrack risk)`);
    }

    zones[zoneKey] = {
      pressureMpa,
      acTrescaMpa,
      tbTrescaMpa,
      sbTrescaMpa,
      exceedsChondrocyte25,
      exceedsSevere30,
      exceedsAcTresca,
      exceedsTbTresca,
      exceedsSbTresca,
    };
  }

  const dominantKnee = [
    { id: 'K1', score: k1Score },
    { id: 'K2', score: k2Score },
    { id: 'K3', score: k3Score },
    { id: 'K4', score: k4Score },
  ].sort((a, b) => b.score - a.score)[0].id;

  const mriBoneBruiseMatch =
    dominantKnee === 'K4'
      ? 'Anterior–Central Medial Tibial Plateau / Kissing Anterior Femoral Condyle (Hyperextension K4: Ant Med AC 67% / SB 83%, Cent Med SB 100%).'
      : dominantKnee === 'K3'
      ? 'Central–Posterior Lateral Tibial Plateau & Lateral Femoral Sulcus (Valgus K3: 4/4 Lat SB microcracks & AC fissures).'
      : dominantKnee === 'K2'
      ? 'Low-impact Anterior-Medial / Central-Lateral contact footprint; typically spares posterior plateau & stays below FEA Tresca failure limits (K2 ITT).'
      : 'Bilateral Posterior & Central Tibial Plateau Bone Bruise ("Kissing Contusion", K1 TFC: Lat Post 77%/62%, Med Cent 62%/62%; +15–30% cartilage swelling).';

  const ptoa = {
    zones,
    thresholdsMpa: FEA_TRESCA_LIMITS_MPA,
    exceeds25MpaCount: Object.values(zones).filter((z) => z.exceedsChondrocyte25).length,
    exceeds30MpaCount: Object.values(zones).filter((z) => z.exceedsSevere30).length,
    ptoaFlags,
    mriBoneBruiseMatch,
  };

  // -------------------------------------------------------------------------
  // 6. Core OpenLESS 2D/3D Jump-Landing Error Items (PaduaLESS.pdf)
  // -------------------------------------------------------------------------
  const lessItems = [
    {
      id: 'kneeFlexIc',
      label: 'Knee Flexion at IC (< 30°)',
      value: Number(kneeFlexIc.toFixed(1)),
      unit: '°',
      threshold: '< 30°',
      error: kneeFlexIc < 30,
      note: kneeFlexIc < 30 ? 'Stiff extended knee at IC increases anterior tibial shear.' : 'Adequate knee flexion at IC.',
    },
    {
      id: 'trunkFlexIc',
      label: 'Trunk Flexion at IC (Upright/Posterior > -5°)',
      value: Number(trunkIc.toFixed(1)),
      unit: '°',
      threshold: '> -5° (lack of forward lean)',
      error: trunkIc > -5,
      note: trunkIc > -5 ? 'Upright/posterior trunk (URL) elevates peak vGRF & quad overload.' : 'Protective forward trunk lean (LFL).',
    },
    {
      id: 'anklePfHeelStrike',
      label: 'Ankle Plantarflexion / Heel-First Contact',
      value: heelStrike ? 'Heel/Flatfoot' : `${ankleDfIc.toFixed(1)}°`,
      unit: '',
      threshold: 'Heel strike or DF > -10°',
      error: heelStrike || ankleDfIc > -10,
      note: heelStrike || ankleDfIc > -10 ? 'Flatfoot/heel landing eliminates calf eccentric shock absorption.' : 'Toe-to-heel plantarflexed landing.',
    },
    {
      id: 'lateralTrunkLean',
      label: 'Lateral Trunk Lean at IC (> 8°)',
      value: Number(Math.abs(latTrunkIc).toFixed(1)),
      unit: '°',
      threshold: '> 8°',
      error: Math.abs(latTrunkIc) > 8,
      note: Math.abs(latTrunkIc) > 8 ? 'Excessive lateral trunk lean raises external KAM.' : 'Controlled coronal trunk alignment.',
    },
    {
      id: 'medialKneeIc',
      label: 'Medial Knee Position at IC (Valgus > 5°)',
      value: Number(valgusIc.toFixed(1)),
      unit: '°',
      threshold: '> 5°',
      error: valgusIc > 5,
      note: valgusIc > 5 ? 'Knee medial to midfoot/ankle at IC.' : 'Neutral frontal alignment at IC.',
    },
    {
      id: 'kneeFlexDisplacement',
      label: 'Knee Flexion Displacement (< 30°)',
      value: Number(kneeFlexDispTotal.toFixed(1)),
      unit: '°',
      threshold: '< 30° ROM',
      error: kneeFlexDispTotal < 30,
      note: kneeFlexDispTotal < 30 ? 'Minimal post-IC sagittal absorption (stiff landing).' : 'Sufficient sagittal flexion excursion.',
    },
    {
      id: 'maxMedialKneeExcursion',
      label: 'Max Medial Knee Excursion (ΔValgus > 8° or Peak > 12°)',
      value: Number(Math.max(deltaValgusP2, deltaValgusP3).toFixed(1)),
      unit: '°',
      threshold: 'Δ > 8° or Peak > 12°',
      error: Math.max(deltaValgusP2, deltaValgusP3) > 8 || peakValgus > 12,
      note:
        Math.max(deltaValgusP2, deltaValgusP3) > 8 || peakValgus > 12
          ? 'Dynamic medial knee collapse during landing.'
          : 'Controlled frontal knee excursion.',
    },
  ];

  const errorCount = lessItems.filter((item) => item.error).length;
  const openLess = {
    items: lessItems,
    errorCount,
    totalItems: lessItems.length,
    overallRisk: errorCount >= 5 ? 'High Risk (Poor)' : errorCount >= 3 ? 'Moderate Risk' : 'Low Risk (Good)',
    referenceNote: 'Core 7-item OpenLESS screen mapped from Padua et al. 17-item LESS (mean 4.92±1.67; Poor >6).',
  };

  // -------------------------------------------------------------------------
  // 7. Ranked Summary Output
  // -------------------------------------------------------------------------
  const knee = {
    K1: {
      code: 'K1',
      name: 'Axial TFC + Upright Heel Landing (URL)',
      score: k1Score,
      rationales: k1Reasons,
    },
    K2: {
      code: 'K2',
      name: 'Internal Tibial Torsion (ITT) & Turf Rotational Traction',
      score: k2Score,
      rationales: k2Reasons,
    },
    K3: {
      code: 'K3',
      name: 'Dynamic Valgus Collapse (Multiplanar TFC + VB + ITR)',
      score: k3Score,
      valgusTimingPhase,
      deltaValgusP2Deg: Number(deltaValgusP2.toFixed(1)),
      deltaValgusP3Deg: Number(deltaValgusP3.toFixed(1)),
      rationales: k3Reasons,
    },
    K4: {
      code: 'K4',
      name: 'Knee Hyperextension (HE)',
      score: k4Score,
      rationales: k4Reasons,
    },
    K5: {
      code: 'K5',
      name: 'Direct External Contact Modifier',
      score: k5Score,
      rationales: k5Reasons,
    },
  };

  const ankle = {
    A1: {
      code: 'A1',
      name: 'High Ankle / Syndesmotic Sprain (ATiFL)',
      score: a1Score,
      rationales: a1Reasons,
    },
    A2: {
      code: 'A2',
      name: 'Deltoid (ADL) / Complex ATiFL+ADL / Fibular Fx',
      score: a2Score,
      rationales: a2Reasons,
    },
    A3: {
      code: 'A3',
      name: 'Lateral Supination Ankle Sprain (ATaFL / CaFL)',
      score: a3Score,
      rationales: a3Reasons,
    },
  };

  const allRanked = [...Object.values(knee), ...Object.values(ankle)].sort((a, b) => b.score - a.score);
  const topScore = allRanked[0]?.score ?? 0;
  const riskTier =
    protectiveAbsorption || (topScore < 42 && openLess.errorCount <= 2)
      ? 'LOW_RISK'
      : topScore < 65
      ? 'MODERATE_RISK'
      : 'HIGH_RISK';
  const riskLabel =
    riskTier === 'LOW_RISK'
      ? 'Low Injury Risk — Protective Soft Landing'
      : riskTier === 'MODERATE_RISK'
      ? 'Moderate Injury Risk'
      : 'High ACL / Lower-Extremity Injury Risk';
  const riskSummary = protectiveAbsorption
    ? `Deep eccentric flexion absorption (Δ${kneeFlexDispTotal.toFixed(0)}°, peak ${maxKneeFlexPost.toFixed(0)}°) with controlled P2 valgus (${deltaValgusP2.toFixed(1)}°) substantially reduces ACL failure risk.`
    : kneeFlexDispTotal < 30 && !p.directContact
    ? `Stiff landing absorption (Δ${kneeFlexDispTotal.toFixed(0)}° < 30°) concentrates vertical/anterior-shear impulse on passive restraints.`
    : `Multiplanar loading profile (${allRanked[0].code}: ${topScore}/100) on ${surface.label}.`;

  return {
    params: {
      ...p,
      surface,
      stiffNmDeg,
    },
    kinetics: {
      estVgrfBw: Number(estVgrfBw.toFixed(2)),
      estVgrfN: Math.round(estVgrfN),
      estTfcKn: Number(estTfcKn.toFixed(2)),
      estKamNm: Number(estKamNm.toFixed(1)),
      estItrNm: Number(estItrNm.toFixed(1)),
      estAnkleTorqueNm: Number(estAnkleTorqueNm.toFixed(1)),
      buttonTransfer,
    },
    landingRisk: {
      tier: riskTier,
      label: riskLabel,
      summary: riskSummary,
      protectiveAbsorption,
      isBarefoot,
      isSoftMat,
      isBilateral,
    },
    knee,
    ankle,
    primaryMechanism: allRanked[0],
    rankedMechanisms: allRanked,
    anatomy,
    ptoa,
    openLess,
  };
}
