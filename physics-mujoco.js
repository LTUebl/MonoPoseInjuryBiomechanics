/**
 * physics-mujoco.js
 *
 * MuJoCo WASM (mujoco-js@0.0.7) lower-extremity jump-landing biomechanics engine.
 * Implements:
 *   - SURFACE_PHYSICS: 6 athletic surface contact models (FieldTurf, AstroPlay, Natural Grass, Turf, Hardwood)
 *   - initMuJoCo(): Singleton WASM loader & /working MEMFS mount
 *   - generateLowerExtremityMJCF(params): Z-Up Winter (2009) articulated lower-extremity MJCF builder
 *   - runPhysicsSimulation(kinematics, params): 500 Hz inverse-tracking + dynamic contact impact solver
 *   - computeAnalyticalFallback(kinematics, params): Fallback solver if WASM fails to load/compile
 *
 * Coordinate Conventions:
 *   - MuJoCo World (Z-Up): +X = Anterior, +Y = Anatomical Left, +Z = Superior (Up), gravity = [0, 0, -9.81]
 *   - Three.js Output (Y-Up): (mx, my, mz) -> (mx, mz, -my); quat (qw, qx, qy, qz) -> (qx, qz, -qy, qw)
 *   - Unified Joint Angles (MASTER_SPECS / Grood & Suntay):
 *       Knee:  + = Flexion (- = Hyperextension), + = Valgus/Abduction, + = Internal Tibial Rotation
 *       Ankle: + = Dorsiflexion (- = Plantarflexion), + = Inversion (- = Eversion), + = Internal Foot Rot
 *       Hip:   + = Flexion, + = Adduction, + = Internal Rotation
 */

import loadMujoco from 'mujoco-js';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const GRAVITY = 9.81;

// ============================================================================
// 1. SURFACE CONTACT PHYSICS PRESETS
// ============================================================================

export const SURFACE_PHYSICS = Object.freeze({
  fieldturf: Object.freeze({
    id: 'fieldturf',
    name: 'FieldTurf (3G Infill)',
    solref: '0.028 1.35',
    solimp: '0.84 0.93 0.022',
    friction: '0.95 0.04 0.025',
    rgba: '0.13 0.44 0.22 1',
    hex: '#227038',
    peakTorqueNm: 118.3,
    rotationalStiffnessScale: 1.38,
    complianceScale: 1.08,
    desc: 'High rotational cleat-infill interlock (118.3 N·m Villwock 2009); elevated ACL & high-ankle risk'
  }),
  astroplay: Object.freeze({
    id: 'astroplay',
    name: 'AstroPlay (Synthetic Turf)',
    solref: '0.025 1.30',
    solimp: '0.86 0.94 0.020',
    friction: '0.95 0.04 0.025',
    rgba: '0.16 0.48 0.25 1',
    hex: '#297a40',
    peakTorqueNm: 116.5,
    rotationalStiffnessScale: 1.35,
    complianceScale: 1.12,
    desc: 'High-traction synthetic turf fibers; elevated sliding and torsional cleat locking'
  }),
  natural_grass_sand: Object.freeze({
    id: 'natural_grass_sand',
    name: 'Natural Grass (Sand-Root)',
    solref: '0.032 1.30',
    solimp: '0.82 0.92 0.026',
    friction: '0.68 0.018 0.012',
    rgba: '0.22 0.50 0.20 1',
    hex: '#388033',
    peakTorqueNm: 95.9,
    rotationalStiffnessScale: 0.95,
    complianceScale: 0.92,
    desc: 'Reinforced sand-root natural turf; moderate divot release (95.9 N·m)'
  }),
  natural_grass_native: Object.freeze({
    id: 'natural_grass_native',
    name: 'Natural Grass (Native Soil)',
    solref: '0.038 1.35',
    solimp: '0.78 0.90 0.032',
    friction: '0.65 0.015 0.01',
    rgba: '0.26 0.46 0.18 1',
    hex: '#42752e',
    peakTorqueNm: 83.1,
    rotationalStiffnessScale: 0.78,
    complianceScale: 0.85,
    desc: 'Compliant native soil grass; lower rotational torque (83.1 N·m) & attenuated impact spike'
  }),
  turf_nylon_root: Object.freeze({
    id: 'turf_nylon_root',
    name: 'Hybrid Nylon-Root Turf',
    solref: '0.026 1.25',
    solimp: '0.86 0.94 0.020',
    friction: '0.82 0.028 0.018',
    rgba: '0.18 0.47 0.24 1',
    hex: '#2e783d',
    peakTorqueNm: 105.0,
    rotationalStiffnessScale: 1.15,
    complianceScale: 1.00,
    desc: 'Stitched hybrid nylon-root turf; intermediate rotational traction and vertical stiffness'
  }),
  hardwood_court: Object.freeze({
    id: 'hardwood_court',
    name: 'Hardwood Court (Maple)',
    solref: '0.012 1.15',
    solimp: '0.92 0.97 0.008',
    friction: '0.85 0.022 0.014',
    rgba: '0.72 0.52 0.30 1',
    hex: '#b8854d',
    peakTorqueNm: 98.0,
    rotationalStiffnessScale: 1.12,
    complianceScale: 1.25,
    desc: 'High-stiffness court surface; rapid vGRF rise time and high rubber-sole shear'
  }),
  gymnastics_mat: Object.freeze({
    id: 'gymnastics_mat',
    name: 'Gymnastics Landing Mat (20 cm Foam Pad)',
    solref: '0.055 1.45',
    solimp: '0.68 0.86 0.055',
    friction: '0.62 0.012 0.008',
    rgba: '0.16 0.34 0.62 1',
    hex: '#28579e',
    peakTorqueNm: 52.0,
    rotationalStiffnessScale: 0.52,
    complianceScale: 0.72,
    desc: 'Compliant 20 cm FIG foam landing pad; prolongs rise time and eliminates cleat traction'
  })
});

function resolveSurface(surfaceId) {
  if (surfaceId && SURFACE_PHYSICS[surfaceId]) return SURFACE_PHYSICS[surfaceId];
  const s = String(surfaceId || '').toLowerCase();
  if (s.includes('gym') || s.includes('mat') || s.includes('pad') || s.includes('foam')) return SURFACE_PHYSICS.gymnastics_mat;
  if (s.includes('astro')) return SURFACE_PHYSICS.astroplay;
  if (s.includes('sand')) return SURFACE_PHYSICS.natural_grass_sand;
  if (s.includes('grass') || s.includes('natural')) return SURFACE_PHYSICS.natural_grass_native;
  if (s.includes('nylon') || s.includes('hybrid')) return SURFACE_PHYSICS.turf_nylon_root;
  if (s.includes('wood') || s.includes('court') || s.includes('hard')) return SURFACE_PHYSICS.hardwood_court;
  return SURFACE_PHYSICS.fieldturf;
}

// ============================================================================
// 2. SINGLETON WASM INITIALIZATION
// ============================================================================

let mujocoInstance = null;
let mujocoInitPromise = null;
const utf8Decoder = new TextDecoder('utf-8');

/**
 * Loads MuJoCo WASM once and mounts `/working` on MEMFS cleanly.
 */
export async function initMuJoCo() {
  if (mujocoInstance) return mujocoInstance;
  if (mujocoInitPromise) return mujocoInitPromise;

  mujocoInitPromise = (async () => {
    const mujoco = await loadMujoco();
    try {
      mujoco.FS.mkdir('/working');
    } catch (_) {
      // Directory already exists across repeated calls
    }
    try {
      mujoco.FS.mount(mujoco.MEMFS, { root: '.' }, '/working');
    } catch (_) {
      // Mount point already active across hot reloads
    }
    mujocoInstance = mujoco;
    return mujoco;
  })();

  try {
    return await mujocoInitPromise;
  } catch (err) {
    mujocoInitPromise = null;
    throw err;
  }
}

// ============================================================================
// 3. ANTHROPOMETRICS (WINTER 2009) & MJCF MODEL BUILDER
// ============================================================================

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function computeWinterAnthropometrics(params = {}) {
  const massKg = clamp(Number(params.massKg) || 82.0, 40, 180);
  const heightM = clamp(Number(params.heightM) || 1.82, 1.40, 2.20);

  // Winter (2009) Table 4.1 segment lengths & mass fractions
  const lThigh = 0.245 * heightM;
  const lShank = 0.246 * heightM;
  const lFoot = 0.152 * heightM;
  const hAnkle = 0.039 * heightM;
  const hipHalfW = 0.096 * heightM;
  const pelvisH = 0.095 * heightM;
  const lTorso = 0.288 * heightM;
  const lHeadNeck = 0.145 * heightM;

  // Mass distribution summing to 1.000 * massKg
  const mPelvis = 0.142 * massKg;
  const mTorso = 0.536 * massKg; // Trunk + head/neck + upper extremities (HAT above L5/S1)
  const mThigh = 0.100 * massKg;
  const mShank = 0.0465 * massKg;
  const mFoot = 0.0145 * massKg;

  return {
    massKg,
    heightM,
    lThigh,
    lShank,
    lFoot,
    hAnkle,
    hipHalfW,
    pelvisH,
    lTorso,
    lHeadNeck,
    mPelvis,
    mTorso,
    mThigh,
    mShank,
    mFoot
  };
}

function cylInertia(mass, radius, length) {
  const iPerp = (mass * (3 * radius * radius + length * length)) / 12;
  const iAxis = 0.5 * mass * radius * radius;
  return `${iPerp.toFixed(5)} ${iPerp.toFixed(5)} ${Math.max(1e-4, iAxis).toFixed(5)}`;
}

/**
 * Generates an articulated 3D MuJoCo Z-Up MJCF XML string for lower-extremity jump landing.
 */
export function generateLowerExtremityMJCF(params = {}) {
  const anthro = computeWinterAnthropometrics(params);
  const surface = resolveSurface(params.surface);
  const shoeStiff = clamp(Number(params.shoeStiff) || 25, 10, 60);

  const {
    massKg,
    lThigh,
    lShank,
    lFoot,
    hAnkle,
    hipHalfW,
    pelvisH,
    lTorso,
    lHeadNeck,
    mPelvis,
    mTorso,
    mThigh,
    mShank,
    mFoot
  } = anthro;

  // Ankle inversion/rotation stiffness scales with footwear/taping constraint (Button/Wei/Meyer 2013)
  const shoeFactor = shoeStiff / 25.0;
  const rThigh = 0.062 * (anthro.heightM / 1.80);
  const rShank = 0.045 * (anthro.heightM / 1.80);
  const rFootCap = 0.022;
  const ankleDrop = Math.max(0.025, hAnkle - rFootCap);

  // Proportional servo gains scaled by body mass for stiff kinematic pose tracking
  const mScale = massKg / 80.0;
  const kpHip = (1600 * mScale).toFixed(1);
  const kvHip = (95 * mScale).toFixed(1);
  const kpKneeFlex = (1500 * mScale).toFixed(1);
  const kvKneeFlex = (85 * mScale).toFixed(1);
  const kpKneeFrontal = (1900 * mScale).toFixed(1);
  const kvKneeFrontal = (110 * mScale).toFixed(1);
  const kpKneeRot = (1100 * mScale).toFixed(1);
  const kvKneeRot = (65 * mScale).toFixed(1);
  const kpAnkleSag = (900 * mScale).toFixed(1);
  const kvAnkleSag = (55 * mScale).toFixed(1);
  const kpAnkleRot = (750 * mScale * shoeFactor).toFixed(1);
  const kvAnkleRot = (45 * mScale * Math.sqrt(shoeFactor)).toFixed(1);
  const kpLumbar = (2100 * mScale).toFixed(1);
  const kvLumbar = (130 * mScale).toFixed(1);

  const heelX = (-0.042 * (anthro.heightM / 1.80)).toFixed(4);
  const toeX = (lFoot - 0.075).toFixed(4);
  const footMidX = (0.045 * (anthro.heightM / 1.80)).toFixed(4);

  const buildLimbXML = (side) => {
    const isLeft = side === 'l';
    const sideSign = isLeft ? 1 : -1;
    const hipY = (sideSign * hipHalfW).toFixed(4);
    const hipZ = (-0.045).toFixed(4);
    const addAxis = isLeft ? '-1 0 0' : '1 0 0';
    const intRotAxis = isLeft ? '0 0 -1' : '0 0 1';
    const valgusAxis = isLeft ? '1 0 0' : '-1 0 0';
    const invAxis = isLeft ? '-1 0 0' : '1 0 0';
    const rgba = isLeft ? '0.26 0.56 0.88 1' : '0.22 0.48 0.78 1';
    const footRgba = isLeft ? '0.18 0.24 0.34 1' : '0.15 0.20 0.29 1';

    return `
      <body name="thigh_${side}" pos="0 ${hipY} ${hipZ}">
        <inertial pos="0 0 ${(-0.433 * lThigh).toFixed(4)}" mass="${mThigh.toFixed(3)}" diaginertia="${cylInertia(mThigh, rThigh, lThigh)}"/>
        <joint name="hip_flex_${side}" type="hinge" pos="0 0 0" axis="0 -1 0" range="-0.7 2.2" damping="${(8 * mScale).toFixed(2)}" stiffness="15"/>
        <joint name="hip_add_${side}" type="hinge" pos="0 0 0" axis="${addAxis}" range="-0.8 0.8" damping="${(6 * mScale).toFixed(2)}" stiffness="15"/>
        <joint name="hip_rot_${side}" type="hinge" pos="0 0 0" axis="${intRotAxis}" range="-0.85 0.85" damping="${(5 * mScale).toFixed(2)}" stiffness="12"/>
        <geom name="geom_thigh_${side}" type="capsule" fromto="0 0 0 0 0 ${(-lThigh).toFixed(4)}" size="${rThigh.toFixed(4)}" rgba="${rgba}" contype="0" conaffinity="0"/>

        <body name="shank_${side}" pos="0 0 ${(-lThigh).toFixed(4)}">
          <inertial pos="0 0 ${(-0.433 * lShank).toFixed(4)}" mass="${mShank.toFixed(3)}" diaginertia="${cylInertia(mShank, rShank, lShank)}"/>
          <joint name="knee_flex_${side}" type="hinge" pos="0 0 0" axis="0 1 0" range="-0.45 2.4" damping="${(6.5 * mScale).toFixed(2)}" stiffness="18"/>
          <joint name="knee_valgus_${side}" type="hinge" pos="0 0 0" axis="${valgusAxis}" range="-0.5 0.5" damping="${(9.0 * mScale).toFixed(2)}" stiffness="45"/>
          <joint name="knee_rot_${side}" type="hinge" pos="0 0 0" axis="${intRotAxis}" range="-0.7 0.7" damping="${(5.5 * mScale).toFixed(2)}" stiffness="28"/>
          <site name="site_knee_${side}" pos="0 0 0" size="0.02"/>
          <geom name="geom_shank_${side}" type="capsule" fromto="0 0 0 0 0 ${(-lShank).toFixed(4)}" size="${rShank.toFixed(4)}" rgba="${rgba}" contype="0" conaffinity="0"/>

          <body name="foot_${side}" pos="0 0 ${(-lShank).toFixed(4)}">
            <inertial pos="${footMidX} 0 ${(-ankleDrop * 0.5).toFixed(4)}" mass="${mFoot.toFixed(3)}" diaginertia="${cylInertia(mFoot, 0.04, lFoot)}"/>
            <joint name="ankle_df_${side}" type="hinge" pos="0 0 0" axis="0 -1 0" range="-1.1 0.85" damping="${(4.0 * mScale).toFixed(2)}" stiffness="14"/>
            <joint name="ankle_inv_${side}" type="hinge" pos="0 0 0" axis="${invAxis}" range="-0.85 0.85" damping="${(3.8 * mScale * shoeFactor).toFixed(2)}" stiffness="${(24 * shoeFactor).toFixed(1)}"/>
            <joint name="ankle_rot_${side}" type="hinge" pos="0 0 0" axis="${intRotAxis}" range="-0.95 0.95" damping="${(3.5 * mScale * shoeFactor).toFixed(2)}" stiffness="${(22 * shoeFactor).toFixed(1)}"/>
            <site name="site_ankle_${side}" pos="0 0 0" size="0.018"/>
            <geom name="geom_${side}_heel" type="capsule" fromto="${heelX} -0.020 ${(-ankleDrop).toFixed(4)} ${heelX} 0.020 ${(-ankleDrop).toFixed(4)}" size="${rFootCap}" rgba="${footRgba}" condim="4" friction="${surface.friction}" solref="${surface.solref}" solimp="${surface.solimp}"/>
            <geom name="geom_${side}_midfoot" type="capsule" fromto="${heelX} 0 ${(-ankleDrop).toFixed(4)} ${toeX} 0 ${(-ankleDrop).toFixed(4)}" size="${rFootCap}" rgba="${footRgba}" condim="4" friction="${surface.friction}" solref="${surface.solref}" solimp="${surface.solimp}"/>
            <geom name="geom_${side}_forefoot" type="capsule" fromto="${toeX} -0.036 ${(-ankleDrop).toFixed(4)} ${toeX} 0.036 ${(-ankleDrop).toFixed(4)}" size="${rFootCap}" rgba="${footRgba}" condim="4" friction="${surface.friction}" solref="${surface.solref}" solimp="${surface.solimp}"/>
            <site name="site_${side}_heel" type="box" pos="${heelX} 0 ${(-ankleDrop).toFixed(4)}" size="0.065 0.055 0.050" rgba="1 0.5 0 0"/>
            <site name="site_${side}_forefoot" type="box" pos="${toeX} 0 ${(-ankleDrop).toFixed(4)}" size="0.075 0.065 0.050" rgba="0 0.8 1 0"/>
          </body>
        </body>
      </body>`;
  };

  return `<mujoco model="lower_extremity_landing">
  <compiler angle="radian" inertiafromgeom="false"/>
  <option timestep="0.002" integrator="implicitfast" iterations="40" tolerance="1e-6" gravity="0 0 -9.81"/>

  <default>
    <joint limited="true" armature="0.012"/>
    <geom margin="0.001"/>
  </default>

  <worldbody>
    <light pos="2 -3 5" dir="-0.3 0.4 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" pos="0 0 0" size="30 30 0.1" condim="4" friction="${surface.friction}" solref="${surface.solref}" solimp="${surface.solimp}" rgba="${surface.rgba}"/>

    <body name="pelvis" pos="0 0 1.05">
      <freejoint name="root"/>
      <inertial pos="0 0 0.02" mass="${mPelvis.toFixed(3)}" diaginertia="${(0.18 * mScale).toFixed(4)} ${(0.14 * mScale).toFixed(4)} ${(0.16 * mScale).toFixed(4)}"/>
      <geom name="geom_pelvis" type="capsule" fromto="0 ${(-hipHalfW).toFixed(4)} -0.02 0 ${hipHalfW.toFixed(4)} -0.02" size="0.082" rgba="0.30 0.36 0.46 1" contype="0" conaffinity="0"/>

      <body name="torso" pos="0 0 ${(pelvisH * 0.55).toFixed(4)}">
        <inertial pos="0 0 ${(0.55 * lTorso).toFixed(4)}" mass="${mTorso.toFixed(3)}" diaginertia="${(1.45 * mScale).toFixed(4)} ${(1.30 * mScale).toFixed(4)} ${(0.45 * mScale).toFixed(4)}"/>
        <joint name="lumbar_flex" type="hinge" pos="0 0 0" axis="0 1 0" range="-0.9 1.3" damping="${(14 * mScale).toFixed(2)}" stiffness="35"/>
        <joint name="lumbar_lat" type="hinge" pos="0 0 0" axis="1 0 0" range="-0.75 0.75" damping="${(14 * mScale).toFixed(2)}" stiffness="35"/>
        <joint name="lumbar_twist" type="hinge" pos="0 0 0" axis="0 0 1" range="-0.85 0.85" damping="${(10 * mScale).toFixed(2)}" stiffness="25"/>
        <geom name="geom_torso" type="capsule" fromto="0 0 0.02 0 0 ${lTorso.toFixed(4)}" size="0.115" rgba="0.36 0.44 0.56 1" contype="0" conaffinity="0"/>
        <geom name="geom_head" type="sphere" pos="0 0 ${(lTorso + lHeadNeck * 0.68).toFixed(4)}" size="0.095" rgba="0.78 0.82 0.88 1" contype="0" conaffinity="0"/>
      </body>

      ${buildLimbXML('l')}
      ${buildLimbXML('r')}
    </body>
  </worldbody>

  <actuator>
    <position name="act_lumbar_flex" joint="lumbar_flex" kp="${kpLumbar}" kv="${kvLumbar}"/>
    <position name="act_lumbar_lat" joint="lumbar_lat" kp="${kpLumbar}" kv="${kvLumbar}"/>
    <position name="act_lumbar_twist" joint="lumbar_twist" kp="${kpLumbar}" kv="${kvLumbar}"/>

    <position name="act_hip_flex_l" joint="hip_flex_l" kp="${kpHip}" kv="${kvHip}"/>
    <position name="act_hip_add_l" joint="hip_add_l" kp="${kpHip}" kv="${kvHip}"/>
    <position name="act_hip_rot_l" joint="hip_rot_l" kp="${kpHip}" kv="${kvHip}"/>
    <position name="act_knee_flex_l" joint="knee_flex_l" kp="${kpKneeFlex}" kv="${kvKneeFlex}"/>
    <position name="act_knee_valgus_l" joint="knee_valgus_l" kp="${kpKneeFrontal}" kv="${kvKneeFrontal}"/>
    <position name="act_knee_rot_l" joint="knee_rot_l" kp="${kpKneeRot}" kv="${kvKneeRot}"/>
    <position name="act_ankle_df_l" joint="ankle_df_l" kp="${kpAnkleSag}" kv="${kvAnkleSag}"/>
    <position name="act_ankle_inv_l" joint="ankle_inv_l" kp="${kpAnkleRot}" kv="${kvAnkleRot}"/>
    <position name="act_ankle_rot_l" joint="ankle_rot_l" kp="${kpAnkleRot}" kv="${kvAnkleRot}"/>

    <position name="act_hip_flex_r" joint="hip_flex_r" kp="${kpHip}" kv="${kvHip}"/>
    <position name="act_hip_add_r" joint="hip_add_r" kp="${kpHip}" kv="${kvHip}"/>
    <position name="act_hip_rot_r" joint="hip_rot_r" kp="${kpHip}" kv="${kvHip}"/>
    <position name="act_knee_flex_r" joint="knee_flex_r" kp="${kpKneeFlex}" kv="${kvKneeFlex}"/>
    <position name="act_knee_valgus_r" joint="knee_valgus_r" kp="${kpKneeFrontal}" kv="${kvKneeFrontal}"/>
    <position name="act_knee_rot_r" joint="knee_rot_r" kp="${kpKneeRot}" kv="${kvKneeRot}"/>
    <position name="act_ankle_df_r" joint="ankle_df_r" kp="${kpAnkleSag}" kv="${kvAnkleSag}"/>
    <position name="act_ankle_inv_r" joint="ankle_inv_r" kp="${kpAnkleRot}" kv="${kvAnkleRot}"/>
    <position name="act_ankle_rot_r" joint="ankle_rot_r" kp="${kpAnkleRot}" kv="${kvAnkleRot}"/>
  </actuator>

  <sensor>
    <touch name="l_heel" site="site_l_heel"/>
    <touch name="l_forefoot" site="site_l_forefoot"/>
    <touch name="r_heel" site="site_r_heel"/>
    <touch name="r_forefoot" site="site_r_forefoot"/>
    <subtreecom name="com_pos" body="pelvis"/>
    <subtreelinvel name="com_vel" body="pelvis"/>
    <force name="knee_l_force" site="site_knee_l"/>
    <torque name="knee_l_torque" site="site_knee_l"/>
    <force name="knee_r_force" site="site_knee_r"/>
    <torque name="knee_r_torque" site="site_knee_r"/>
    <force name="ankle_l_force" site="site_ankle_l"/>
    <torque name="ankle_l_torque" site="site_ankle_l"/>
    <force name="ankle_r_force" site="site_ankle_r"/>
    <torque name="ankle_r_torque" site="site_ankle_r"/>
  </sensor>
</mujoco>`;
}

// ============================================================================
// 4. KINEMATIC INTERPOLATION & COORDINATE CONVERSION HELPERS
// ============================================================================

function getName(model, adr) {
  if (!model || !model.names || adr == null || adr < 0) return '';
  let end = adr;
  while (end < model.names.length && model.names[end] !== 0) end++;
  return utf8Decoder.decode(model.names.subarray(adr, end));
}

function buildNameIndexMap(model, count, adrField) {
  const map = {};
  const adrs = model[adrField];
  for (let i = 0; i < count; i++) {
    const name = getName(model, adrs ? adrs[i] : -1);
    if (name) map[name] = i;
  }
  return map;
}

function toRadMultiplier(kinematics) {
  if (kinematics && kinematics.units === 'rad') return 1;
  return DEG2RAD;
}

function sampleSeries(arr, tArr, tQuery, fallbackVal = 0) {
  if (!Array.isArray(arr) && !ArrayBuffer.isView(arr)) return fallbackVal;
  const n = arr.length;
  if (n === 0) return fallbackVal;
  if (n === 1 || !tArr || tArr.length !== n) return Number(arr[0]) || fallbackVal;

  if (tQuery <= tArr[0]) return Number(arr[0]) || 0;
  if (tQuery >= tArr[n - 1]) return Number(arr[n - 1]) || 0;

  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (tArr[mid] <= tQuery) lo = mid;
    else hi = mid;
  }
  const dt = tArr[hi] - tArr[lo];
  const alpha = dt > 1e-7 ? (tQuery - tArr[lo]) / dt : 0;
  const a = Number(arr[lo]) || 0;
  const b = Number(arr[hi]) || 0;
  return a + (b - a) * alpha;
}

/**
 * Extracts normalized target joint angles (radians) at time `tQuery` from `kinematics`.
 */
function sampleKinematicTargets(kinematics, tQuery, degToRad) {
  const tArr = kinematics?.tRealSec;
  const kFlexL = sampleSeries(kinematics?.kneeFlexL, tArr, tQuery, 20) * degToRad;
  const kFlexR = sampleSeries(kinematics?.kneeFlexR, tArr, tQuery, 24) * degToRad;
  const kValgL = sampleSeries(kinematics?.kneeValgusL, tArr, tQuery, 3) * degToRad;
  const kValgR = sampleSeries(kinematics?.kneeValgusR, tArr, tQuery, 2) * degToRad;
  const kRotL = sampleSeries(kinematics?.kneeRotL, tArr, tQuery, 0) * degToRad;
  const kRotR = sampleSeries(kinematics?.kneeRotR, tArr, tQuery, 0) * degToRad;

  const hFlexL = sampleSeries(kinematics?.hipFlexL, tArr, tQuery, 28) * degToRad;
  const hFlexR = sampleSeries(kinematics?.hipFlexR, tArr, tQuery, 30) * degToRad;
  const hAddL = sampleSeries(kinematics?.hipAddL, tArr, tQuery, 0) * degToRad;
  const hAddR = sampleSeries(kinematics?.hipAddR, tArr, tQuery, 0) * degToRad;
  const hRotL = sampleSeries(kinematics?.hipRotL, tArr, tQuery, 0) * degToRad;
  const hRotR = sampleSeries(kinematics?.hipRotR, tArr, tQuery, 0) * degToRad;

  const aDfL = sampleSeries(kinematics?.ankleDfL, tArr, tQuery, -15) * degToRad;
  const aDfR = sampleSeries(kinematics?.ankleDfR, tArr, tQuery, -18) * degToRad;
  const aInvL = sampleSeries(kinematics?.ankleInvL, tArr, tQuery, 0) * degToRad;
  const aInvR = sampleSeries(kinematics?.ankleInvR, tArr, tQuery, 0) * degToRad;
  const aRotL = sampleSeries(kinematics?.ankleRotL, tArr, tQuery, 0) * degToRad;
  const aRotR = sampleSeries(kinematics?.ankleRotR, tArr, tQuery, 0) * degToRad;

  // Trunk inclination (+ = posterior/upright URL in pose-pipeline -> negate for MJCF forward lumbar_flex)
  const trunkSag = -sampleSeries(kinematics?.trunkInclination, tArr, tQuery, 0) * degToRad;
  const trunkLat = sampleSeries(kinematics?.lateralTrunkLean, tArr, tQuery, 0) * degToRad;
  const trunkTwist = sampleSeries(kinematics?.trunkTwist, tArr, tQuery, 0) * degToRad;

  return {
    lumbar_flex: clamp(trunkSag, -0.85, 1.25),
    lumbar_lat: clamp(trunkLat, -0.7, 0.7),
    lumbar_twist: clamp(trunkTwist, -0.8, 0.8),
    hip_flex_l: clamp(hFlexL, -0.65, 2.1),
    hip_add_l: clamp(hAddL, -0.75, 0.75),
    hip_rot_l: clamp(hRotL, -0.8, 0.8),
    knee_flex_l: clamp(kFlexL, -0.43, 2.35),
    knee_valgus_l: clamp(kValgL, -0.48, 0.48),
    knee_rot_l: clamp(kRotL, -0.65, 0.65),
    ankle_df_l: clamp(aDfL, -1.05, 0.8),
    ankle_inv_l: clamp(aInvL, -0.8, 0.8),
    ankle_rot_l: clamp(aRotL, -0.9, 0.9),
    hip_flex_r: clamp(hFlexR, -0.65, 2.1),
    hip_add_r: clamp(hAddR, -0.75, 0.75),
    hip_rot_r: clamp(hRotR, -0.8, 0.8),
    knee_flex_r: clamp(kFlexR, -0.43, 2.35),
    knee_valgus_r: clamp(kValgR, -0.48, 0.48),
    knee_rot_r: clamp(kRotR, -0.65, 0.65),
    ankle_df_r: clamp(aDfR, -1.05, 0.8),
    ankle_inv_r: clamp(aInvR, -0.8, 0.8),
    ankle_rot_r: clamp(aRotR, -0.9, 0.9)
  };
}

/**
 * Converts MuJoCo Z-Up position [mx, my, mz] to Three.js Y-Up [mx, mz, -my].
 */
function mjPosToThree(mx, my, mz) {
  return [
    Number(mx.toFixed(4)),
    Number(mz.toFixed(4)),
    Number((-my).toFixed(4))
  ];
}

/**
 * Converts MuJoCo quaternion [qw, qx, qy, qz] (Z-Up) to Three.js quaternion [qx, qz, -qy, qw] (Y-Up).
 */
function mjQuatToThree(qw, qx, qy, qz) {
  return [
    Number(qx.toFixed(5)),
    Number(qz.toFixed(5)),
    Number((-qy).toFixed(5)),
    Number(qw.toFixed(5))
  ];
}

function filterJitteryTriple(vPrev2, vPrev1, vCurr, jitterTol) {
  const d1 = vPrev1 - vPrev2;
  const d2 = vCurr - vPrev1;
  if (d1 * d2 < 0) {
    const osc = Math.abs(d1 - d2);
    const relTol = Math.max(jitterTol, 0.35 * Math.max(Math.abs(vPrev1), Math.abs(vCurr), 1.0));
    if (osc > relTol) {
      return 0.2 * vPrev2 + 0.6 * vPrev1 + 0.2 * vCurr;
    }
  }
  return vCurr;
}

// ============================================================================
// 5. SHARED MEYER LAB JOINT KINETIC MODEL (TFC, KAM, ATS, ITR, ANKLE ER)
// ============================================================================

/**
 * Computes internal knee & ankle injury kinetics from contact GRFs, joint kinematics,
 * joint constraint torques, and subject-specific anatomical parameters (Meyer Lab equations).
 */
function computeJointKineticsStep({
  vGrfInjN,
  apGrfInjN,
  mlGrfInjN,
  bwN,
  massKg,
  heightM,
  kneeFlexRad,
  kneeFlexVelRadS,
  kneeValgusRad,
  kneeRotRad,
  ankleDfRad,
  ankleInvRad,
  ankleRotRad,
  trunkInclRad,
  rawKneeExtMomentNm,
  rawKneeKamNm,
  rawKneeItrNm,
  rawAnkleErNm,
  rawAnkleDfNm,
  surface,
  shoeStiff,
  ptsDeg,
  mtdMm,
  directContact,
  isImpactPhase
}) {
  const kneeFlexDeg = kneeFlexRad * RAD2DEG;
  const ptsRad = (clamp(Number(ptsDeg) || 10, 2, 22)) * DEG2RAD;
  const mtdFactor = clamp((2.5 - (Number(mtdMm) || 2.0)) / 1.0, -0.5, 1.5); // Shallow MTD (<2.0 mm vs 2.5 mm M baseline) amplifies shear/ITR
  const shoeFactor = clamp((Number(shoeStiff) || 25) / 25, 0.15, 2.2);

  // 1. Axial bone-on-bone transmission along tibia + patellar-tendon compressive pull
  const shankTiltCos = Math.max(0.55, Math.cos(Math.min(1.0, Math.abs(kneeFlexRad * 0.45))));
  const axialBoneN = Math.max(0, vGrfInjN) * 0.94 * shankTiltCos;

  // Knee extensor moment demand (Shimokochi 2012: URL trunkInclRad <= 0 [posterior/upright lumbar_flex] increases extensor moment ~56%)
  const urlFactor = trunkInclRad < 0 ? 1.0 + Math.min(0.45, Math.abs(trunkInclRad) * 1.4) : Math.max(0.72, 1.0 - trunkInclRad * 0.45);
  const grfLeverArmM = Math.max(0.025, 0.055 * Math.sin(Math.max(0.18, kneeFlexRad)) + (ankleDfRad > -0.15 ? 0.032 : 0.012));
  const estExtMomentNm = Math.max(
    Math.min(Math.abs(rawKneeExtMomentNm), 240),
    Math.max(0, vGrfInjN) * grfLeverArmM * urlFactor + Math.max(0, -apGrfInjN) * (0.28 * heightM * 0.25)
  );

  // Patellar tendon moment arm (~0.042 m at 15-35 deg flexion) and elevation angle alpha_PT
  const rPt = 0.040 + 0.005 * Math.sin(clamp(kneeFlexRad, 0, Math.PI / 2));
  const fQuadN = isImpactPhase ? clamp(estExtMomentNm / rPt, 0, 3.2 * bwN) : clamp(estExtMomentNm / rPt, 0, 1.2 * bwN);
  const alphaPtRad = clamp(24 - 0.34 * Math.max(0, kneeFlexDeg), 0, 28) * DEG2RAD;

  const tfCompression_kN = (axialBoneN + fQuadN * Math.cos(alphaPtRad)) / 1000;

  // 2. External Knee Abduction Moment (KAM, N·m)
  const valgusLeverM = 0.028 * Math.sin(kneeValgusRad) + (directContact && isImpactPhase ? 0.055 : 0);
  const contactBlowNm = directContact && isImpactPhase ? 0.35 * vGrfInjN * 0.14 : 0;
  const clampedRawKam = clamp(rawKneeKamNm, -95, 95);
  const extKAM_Nm =
    0.30 * clampedRawKam +
    0.70 * (Math.max(0, vGrfInjN) * valgusLeverM + mlGrfInjN * 0.16 * heightM * 0.22) +
    contactBlowNm;

  // 3. Anterior Tibial Shear (ATS, N): Patellar tendon + PTS*TFC + braking ground shear
  const ptAntShearN = fQuadN * Math.sin(alphaPtRad);
  const slopeShearN = Math.tan(ptsRad) * (tfCompression_kN * 1000) * (1 + 0.12 * mtdFactor);
  const groundBrakingShearN = Math.max(0, -apGrfInjN) * 0.38;
  // Hamstring co-contraction protection increases with deeper knee flexion (>35 deg)
  const hamProtectionN = kneeFlexDeg > 30 ? Math.min(ptAntShearN * 0.35, (kneeFlexDeg - 30) * 8.5) : 0;
  const ats_N = Math.max(0, ptAntShearN + slopeShearN + groundBrakingShearN - hamProtectionN);

  // 4. Knee Internal Tibial Torque (ITR, N·m) — surface traction + Kiapour (2014) axial-to-ITR coupling
  const rotCouplingGain = clamp(0.45 + 0.55 * (Math.max(0, kneeRotRad) / 0.18), 0.35, 1.35);
  const kiapourCouplingNm = (tfCompression_kN * 1.45) * (1 + 0.18 * mtdFactor) * rotCouplingGain;
  const surfaceTractionScale = surface.rotationalStiffnessScale;
  const plantedRatio = clamp(vGrfInjN / (1.2 * bwN), 0, 1.5);
  const clampedRawItr = clamp(rawKneeItrNm, -85, 85);
  const itr_Nm =
    0.50 * clampedRawItr * surfaceTractionScale +
    0.50 * (Math.sin(kneeRotRad) * 65 * surfaceTractionScale * plantedRatio) +
    kiapourCouplingNm * (kneeRotRad >= -0.05 ? 1 : 0.35);

  // 5. Ankle External Rotation Torque & Dorsiflexion Moment (Button/Wei/Meyer 2013)
  const ankleErCoupled =
    0.55 * rawAnkleErNm +
    0.45 * (-Math.sin(ankleRotRad) * 58 * shoeFactor * surfaceTractionScale * plantedRatio) +
    (ankleInvRad < -0.15 ? Math.abs(ankleInvRad) * 32 * plantedRatio : 0); // Pre-eversion subtalar unlocking boost

  const ankleDfMoment_Nm =
    0.6 * rawAnkleDfNm +
    0.4 * (Math.max(0, vGrfInjN) * 0.085 * Math.cos(clamp(ankleDfRad, -0.8, 0.8)));

  // Suppression of high-frequency velocity spikes in passive terms
  void kneeFlexVelRadS;
  void massKg;

  return {
    tfCompression_kN: Number(tfCompression_kN.toFixed(3)),
    extKAM_Nm: Number(extKAM_Nm.toFixed(2)),
    ats_N: Number(ats_N.toFixed(1)),
    itr_Nm: Number(itr_Nm.toFixed(2)),
    ankleErTorque_Nm: Number(ankleErCoupled.toFixed(2)),
    ankleDfMoment_Nm: Number(ankleDfMoment_Nm.toFixed(2))
  };
}

// ============================================================================
// 6. FULL 500 Hz MUJOCO WASM SIMULATION RUNNER
// ============================================================================

function computeLandingWindow(kinematics) {
  const tArr = kinematics?.tRealSec;
  const hasT = Array.isArray(tArr) && tArr.length >= 2;
  const icIdx = clamp(
    Number(kinematics?.events?.icIdx ?? Math.floor((tArr?.length || 1) * 0.25)),
    0,
    Math.max(0, (tArr?.length || 1) - 1)
  );
  const tIC = hasT ? Number(tArr[icIdx]) : 0.15;
  const tFirst = hasT ? Number(tArr[0]) : 0;
  const tLast = hasT ? Number(tArr[tArr.length - 1]) : 0.60;

  // Window: [tIC - 0.15, tIC + 0.45], ensuring at least 0.08 s pre-IC flight for clean drop alignment
  const tStart = Math.min(tIC - 0.08, Math.max(tFirst, tIC - 0.15));
  const tEnd = Math.max(tIC + 0.25, Math.min(tLast, tIC + 0.45));
  return { tIC, tStart, tEnd };
}

function estimateDropVz0(kinematics, params, dtFlight) {
  // Typical single-leg / athletic landing impact velocity ~ -2.3 to -3.5 m/s (0.27-0.62 m CoM drop)
  const dropH = clamp(Number(params?.dropHeightM) || 0.38, 0.15, 1.2);
  let vImpact = -Math.sqrt(2 * GRAVITY * dropH);
  if (Number.isFinite(Number(params?.v0z))) {
    return Number(params.v0z);
  }
  void kinematics;
  // v0z = vImpact + g * dtFlight (since vz(tIC) = v0z - g * dtFlight = vImpact)
  return vImpact + GRAVITY * dtFlight;
}

/**
 * Runs the 500 Hz MuJoCo WASM lower-extremity simulation over the critical landing window.
 * Falls back cleanly to `computeAnalyticalFallback` if WASM fails to load or compile.
 */
export async function runPhysicsSimulation(kinematics = {}, params = {}) {
  try {
    const mujoco = await initMuJoCo();
    const mjcfXml = generateLowerExtremityMJCF(params);
    const xmlPath = '/working/lower_extremity_landing.xml';
    mujoco.FS.writeFile(xmlPath, mjcfXml);

    let model = null;
    let data = null;

    try {
      model = mujoco.MjModel.loadFromXML(xmlPath);
      if (!model) throw new Error('MuJoCo failed to compile lower_extremity_landing.xml');
      data = new mujoco.MjData(model);
      if (!data) throw new Error('MuJoCo failed to allocate MjData');

      return executeMuJoCoWindow(mujoco, model, data, kinematics, params);
    } finally {
      if (data && typeof data.delete === 'function') data.delete();
      if (model && typeof model.delete === 'function') model.delete();
    }
  } catch (err) {
    console.warn('[physics-mujoco] MuJoCo WASM unavailable, switching to analytical fallback:', err);
    return computeAnalyticalFallback(kinematics, params);
  }
}

function executeMuJoCoWindow(mujoco, model, data, kinematics, params) {
  const anthro = computeWinterAnthropometrics(params);
  const surface = resolveSurface(params.surface);
  const bwN = anthro.massKg * GRAVITY;
  const injuredSide = String(params.injuredSide || 'left').toLowerCase().startsWith('r') ? 'r' : 'l';
  const degToRad = toRadMultiplier(kinematics);

  const { tIC, tStart, tEnd } = computeLandingWindow(kinematics);
  const dt = model.opt?.timestep || 0.002; // 500 Hz
  const totalDuration = Math.max(0.30, tEnd - tStart);
  const totalSteps = Math.max(10, Math.round(totalDuration / dt));
  const dtFlight = Math.max(0.06, tIC - tStart);

  // Build name -> index lookups
  const bodyIdx = buildNameIndexMap(model, model.nbody, 'name_bodyadr');
  const jointIdx = buildNameIndexMap(model, model.njnt, 'name_jntadr');
  const actIdx = buildNameIndexMap(model, model.nu, 'name_actuatoradr');
  const sensorIdx = buildNameIndexMap(model, model.nsensor, 'name_sensoradr');
  const geomIdx = buildNameIndexMap(model, model.ngeom, 'name_geomadr');

  const trackedBodyKeys = ['pelvis', 'torso', 'thigh_l', 'shank_l', 'foot_l', 'thigh_r', 'shank_r', 'foot_r'];
  const jointNames = [
    'lumbar_flex', 'lumbar_lat', 'lumbar_twist',
    'hip_flex_l', 'hip_add_l', 'hip_rot_l',
    'knee_flex_l', 'knee_valgus_l', 'knee_rot_l',
    'ankle_df_l', 'ankle_inv_l', 'ankle_rot_l',
    'hip_flex_r', 'hip_add_r', 'hip_rot_r',
    'knee_flex_r', 'knee_valgus_r', 'knee_rot_r',
    'ankle_df_r', 'ankle_inv_r', 'ankle_rot_r'
  ];

  // Helper to apply target angles to both qpos and ctrl
  const setTargets = (targets, writeQpos = false) => {
    for (const jName of jointNames) {
      const val = targets[jName] || 0;
      const aId = actIdx[`act_${jName}`];
      if (aId != null && data.ctrl) data.ctrl[aId] = val;
      if (writeQpos) {
        const jId = jointIdx[jName];
        if (jId != null && model.jnt_qposadr) {
          data.qpos[model.jnt_qposadr[jId]] = val;
        }
      }
    }
  };

  // Step A: Evaluate exact lowest foot contact height at t_IC pose to calibrate drop height
  const icTargets = sampleKinematicTargets(kinematics, tIC, degToRad);
  data.qpos[0] = 0;
  data.qpos[1] = 0;
  data.qpos[2] = 1.10;
  data.qpos[3] = 1; data.qpos[4] = 0; data.qpos[5] = 0; data.qpos[6] = 0;
  setTargets(icTargets, true);
  mujoco.mj_forward(model, data);

  // Measure lowest foot point on injured limb (or bilateral min if double-leg)
  const injuredFootGeoms = injuredSide === 'l'
    ? ['geom_l_heel', 'geom_l_midfoot', 'geom_l_forefoot']
    : ['geom_r_heel', 'geom_r_midfoot', 'geom_r_forefoot'];
  let minFootZ = Infinity;
  for (const gName of injuredFootGeoms) {
    const gId = geomIdx[gName];
    if (gId != null && data.geom_xpos) {
      const gRadius = model.geom_size ? model.geom_size[gId * 3] : 0.022;
      const zBottom = data.geom_xpos[gId * 3 + 2] - gRadius;
      if (zBottom < minFootZ) minFootZ = zBottom;
    }
  }
  if (!Number.isFinite(minFootZ)) minFootZ = 0.05;
  const pelvisZAtIC = Math.max(0.55, 1.10 - minFootZ + 0.002);

  // Step B: Initialize state at tStart so projectile trajectory impacts z=0 right at tIC
  const startTargets = sampleKinematicTargets(kinematics, tStart, degToRad);
  const vz0 = estimateDropVz0(kinematics, params, dtFlight);
  const pelvisZStart = pelvisZAtIC - vz0 * dtFlight + 0.5 * GRAVITY * dtFlight * dtFlight;

  data.qpos[0] = 0;
  data.qpos[1] = 0;
  data.qpos[2] = Math.max(pelvisZAtIC + 0.02, pelvisZStart);
  data.qpos[3] = 1; data.qpos[4] = 0; data.qpos[5] = 0; data.qpos[6] = 0;
  setTargets(startTargets, true);

  for (let i = 0; i < data.qvel.length; i++) data.qvel[i] = 0;
  data.qvel[2] = vz0;
  if (Number.isFinite(Number(params.approachSpeedMs))) {
    data.qvel[0] = clamp(Number(params.approachSpeedMs), -4, 6);
  }
  mujoco.mj_forward(model, data);

  // Output buffers at full 500 Hz, then cleanly downsampled
  const rawSamples = [];
  const hasRnePost = typeof mujoco.mj_rnePostConstraint === 'function';
  const fzHist = [0, 0];
  const fxHist = [0, 0];
  const fyHist = [0, 0];

  const readVec3Sensor = (name) => {
    const sId = sensorIdx[name];
    if (sId == null || !model.sensor_adr || !data.sensordata) return null;
    const a = model.sensor_adr[sId];
    return [data.sensordata[a], data.sensordata[a + 1], data.sensordata[a + 2]];
  };

  const readScalarSensor = (name) => {
    const sId = sensorIdx[name];
    if (sId == null || !model.sensor_adr || !data.sensordata) return 0;
    return data.sensordata[model.sensor_adr[sId]] || 0;
  };

  const readJntPos = (name) => {
    const jId = jointIdx[name];
    return jId != null ? data.qpos[model.jnt_qposadr[jId]] : 0;
  };

  const readJntVel = (name) => {
    const jId = jointIdx[name];
    return jId != null ? data.qvel[model.jnt_dofadr[jId]] : 0;
  };

  const readActForce = (name) => {
    const aId = actIdx[`act_${name}`];
    return aId != null && data.actuator_force ? data.actuator_force[aId] : 0;
  };

  for (let step = 0; step <= totalSteps; step++) {
    const tReal = tStart + step * dt;
    const tRelIcMs = (tReal - tIC) * 1000;
    const targets = sampleKinematicTargets(kinematics, tReal, degToRad);
    setTargets(targets, false);

    // Subtle upright pelvis stabilization (pitch/roll/yaw + lateral drift damping)
    // leaving vertical Z motion completely free under gravity & ground contact!
    if (data.qfrc_applied) {
      // Orientation error from identity quaternion (qw, qx, qy, qz)
      const qx = data.qpos[4];
      const qy = data.qpos[5];
      const qz = data.qpos[6];
      data.qfrc_applied[0] = -45 * anthro.massKg * (data.qpos[0] * 0.6) - 18 * data.qvel[0];
      data.qfrc_applied[1] = -60 * anthro.massKg * (data.qpos[1] * 0.8) - 24 * data.qvel[1];
      data.qfrc_applied[2] = 0; // Vertical Z completely unconstrained!
      data.qfrc_applied[3] = -950 * qx - 85 * data.qvel[3];
      data.qfrc_applied[4] = -950 * qy - 85 * data.qvel[4];
      data.qfrc_applied[5] = -650 * qz - 65 * data.qvel[5];
    }

    if (step > 0) {
      mujoco.mj_step(model, data);
    }
    if (hasRnePost) {
      mujoco.mj_rnePostConstraint(model, data);
    }

    // Contact forces from data.cfrc_ext on foot_l and foot_r + touch sensors
    const flIdx = bodyIdx.foot_l;
    const frIdx = bodyIdx.foot_r;
    const cfrcL = flIdx != null ? [
      data.cfrc_ext[flIdx * 6 + 3],
      data.cfrc_ext[flIdx * 6 + 4],
      Math.max(0, data.cfrc_ext[flIdx * 6 + 5])
    ] : [0, 0, 0];
    const cfrcR = frIdx != null ? [
      data.cfrc_ext[frIdx * 6 + 3],
      data.cfrc_ext[frIdx * 6 + 4],
      Math.max(0, data.cfrc_ext[frIdx * 6 + 5])
    ] : [0, 0, 0];

    const touchL = Math.max(0, readScalarSensor('l_heel')) + Math.max(0, readScalarSensor('l_forefoot'));
    const touchR = Math.max(0, readScalarSensor('r_heel')) + Math.max(0, readScalarSensor('r_forefoot'));
    if (touchL > cfrcL[2] && cfrcL[2] < 50) cfrcL[2] = touchL;
    if (touchR > cfrcR[2] && cfrcR[2] < 50) cfrcR[2] = touchR;

    const rawFzN = cfrcL[2] + cfrcR[2];
    const rawFxN = cfrcL[0] + cfrcR[0];
    const rawFyN = cfrcL[1] + cfrcR[1];

    const fzN = step >= 2 ? filterJitteryTriple(fzHist[0], fzHist[1], rawFzN, 0.25 * bwN) : rawFzN;
    const fxN = step >= 2 ? filterJitteryTriple(fxHist[0], fxHist[1], rawFxN, 0.18 * bwN) : rawFxN;
    const fyN = step >= 2 ? filterJitteryTriple(fyHist[0], fyHist[1], rawFyN, 0.18 * bwN) : rawFyN;
    fzHist[0] = fzHist[1]; fzHist[1] = rawFzN;
    fxHist[0] = fxHist[1]; fxHist[1] = rawFxN;
    fyHist[0] = fyHist[1]; fyHist[1] = rawFyN;

    const injCfrc = injuredSide === 'l' ? cfrcL : cfrcR;
    const isImpactPhase = rawFzN > 0.15 * bwN || tRelIcMs >= -2;
    const isBilateral = Boolean(kinematics?.summary?.isBilateralLanding);
    const flexDisp = Number(kinematics?.summary?.kneeFlexDispTotal ?? 30);
    const activeCushionGain = isBilateral && flexDisp >= 45 ? 0.78 : 1.0;

    // Native MuJoCo joint torque sensors + actuator forces on injured limb
    const kneeTorqueVec = readVec3Sensor(`knee_${injuredSide}_torque`) || [0, 0, 0];
    const ankleTorqueVec = readVec3Sensor(`ankle_${injuredSide}_torque`) || [0, 0, 0];

    const rawKneeExtMomentNm = Math.max(Math.abs(readActForce(`knee_flex_${injuredSide}`)), Math.abs(kneeTorqueVec[1]));
    const rawKneeKamNm = 0.5 * readActForce(`knee_valgus_${injuredSide}`) + 0.5 * (injuredSide === 'l' ? kneeTorqueVec[0] : -kneeTorqueVec[0]);
    const rawKneeItrNm = 0.5 * readActForce(`knee_rot_${injuredSide}`) + 0.5 * (injuredSide === 'l' ? -kneeTorqueVec[2] : kneeTorqueVec[2]);
    const rawAnkleErNm = 0.5 * (-readActForce(`ankle_rot_${injuredSide}`)) + 0.5 * (injuredSide === 'l' ? ankleTorqueVec[2] : -ankleTorqueVec[2]);
    const rawAnkleDfNm = Math.max(Math.abs(readActForce(`ankle_df_${injuredSide}`)), Math.abs(ankleTorqueVec[1]));

    const kinetics = computeJointKineticsStep({
      vGrfInjN: Math.max(injCfrc[2], rawFzN * (isBilateral ? 0.52 : 0.65)) * activeCushionGain,
      apGrfInjN: injCfrc[0] * activeCushionGain,
      mlGrfInjN: (injuredSide === 'l' ? injCfrc[1] : -injCfrc[1]) * activeCushionGain,
      bwN,
      massKg: anthro.massKg,
      heightM: anthro.heightM,
      kneeFlexRad: readJntPos(`knee_flex_${injuredSide}`),
      kneeFlexVelRadS: readJntVel(`knee_flex_${injuredSide}`),
      kneeValgusRad: readJntPos(`knee_valgus_${injuredSide}`),
      kneeRotRad: readJntPos(`knee_rot_${injuredSide}`),
      ankleDfRad: readJntPos(`ankle_df_${injuredSide}`),
      ankleInvRad: readJntPos(`ankle_inv_${injuredSide}`),
      ankleRotRad: readJntPos(`ankle_rot_${injuredSide}`),
      trunkInclRad: readJntPos('lumbar_flex'),
      rawKneeExtMomentNm,
      rawKneeKamNm,
      rawKneeItrNm,
      rawAnkleErNm,
      rawAnkleDfNm,
      surface,
      shoeStiff: params.shoeStiff,
      ptsDeg: params.ptsDeg,
      mtdMm: params.mtdMm,
      directContact: Boolean(params.directContact),
      isImpactPhase
    });

    // CoM in Three.js Y-up coords
    const comMj = readVec3Sensor('com_pos') || [data.xpos[1 * 3], data.xpos[1 * 3 + 1], data.xpos[1 * 3 + 2]];
    const comThree = mjPosToThree(comMj[0], comMj[1], comMj[2]);

    // CoP on floor (y = 0 in Three.js) weighted by injured/bilateral foot positions & heel/forefoot touch
    const injFootId = bodyIdx[`foot_${injuredSide}`];
    const injPosMj = injFootId != null ? [data.xpos[injFootId * 3], data.xpos[injFootId * 3 + 1], 0] : [0, 0, 0];
    const hTouch = readScalarSensor(`${injuredSide}_heel`);
    const fTouch = readScalarSensor(`${injuredSide}_forefoot`);
    const copShiftX = (hTouch + fTouch) > 1 ? ((fTouch - hTouch) / (hTouch + fTouch)) * 0.08 : 0.03;
    const copThree = mjPosToThree(injPosMj[0] + copShiftX, injPosMj[1], 0);

    // Body transforms in Three.js Y-up coords
    const bodies = {};
    for (const bName of trackedBodyKeys) {
      const bId = bodyIdx[bName];
      if (bId == null) continue;
      bodies[bName] = {
        pos: mjPosToThree(data.xpos[bId * 3], data.xpos[bId * 3 + 1], data.xpos[bId * 3 + 2]),
        quat: mjQuatToThree(
          data.xquat[bId * 4],
          data.xquat[bId * 4 + 1],
          data.xquat[bId * 4 + 2],
          data.xquat[bId * 4 + 3]
        )
      };
    }

    rawSamples.push({
      tReal,
      tRelIcMs,
      vGRF_BW: Number((fzN / bwN).toFixed(3)),
      apGRF_BW: Number((fxN / bwN).toFixed(3)),
      mlGRF_BW: Number((fyN / bwN).toFixed(3)),
      ...kinetics,
      comPos: comThree,
      copPos: copThree,
      bodies,
      grfVecL: mjPosToThree(cfrcL[0], cfrcL[1], cfrcL[2]),
      grfVecR: mjPosToThree(cfrcR[0], cfrcR[1], cfrcR[2])
    });
  }

  // Evaluate ground-referenced MuJoCo kinematics for frames outside the 500 Hz impact window
  const allFootGeoms = [
    'geom_l_heel', 'geom_l_midfoot', 'geom_l_forefoot',
    'geom_r_heel', 'geom_r_midfoot', 'geom_r_forefoot'
  ];
  const evalMuJoCoKinematicPose = (tRealQuery, liftM, modeTag, blendRef, blendWeight) => {
    const targets = sampleKinematicTargets(kinematics, tRealQuery, degToRad);
    data.qpos[0] = 0;
    data.qpos[1] = 0;
    data.qpos[2] = 1.10;
    data.qpos[3] = 1; data.qpos[4] = 0; data.qpos[5] = 0; data.qpos[6] = 0;
    setTargets(targets, true);
    mujoco.mj_forward(model, data);

    let minZ = Infinity;
    for (const gName of allFootGeoms) {
      const gId = geomIdx[gName];
      if (gId != null && data.geom_xpos) {
        const gRadius = model.geom_size ? model.geom_size[gId * 3] : 0.022;
        const zb = data.geom_xpos[gId * 3 + 2] - gRadius;
        if (zb < minZ) minZ = zb;
      }
    }
    if (!Number.isFinite(minZ)) minZ = 0.05;
    data.qpos[2] = Math.max(0.45, 1.10 - minZ + Math.max(0, liftM));
    mujoco.mj_forward(model, data);

    const bodies = {};
    for (const bName of trackedBodyKeys) {
      const bId = bodyIdx[bName];
      if (bId == null) continue;
      bodies[bName] = {
        pos: mjPosToThree(data.xpos[bId * 3], data.xpos[bId * 3 + 1], data.xpos[bId * 3 + 2]),
        quat: mjQuatToThree(
          data.xquat[bId * 4],
          data.xquat[bId * 4 + 1],
          data.xquat[bId * 4 + 2],
          data.xquat[bId * 4 + 3]
        )
      };
    }

    const comMj = readVec3Sensor('com_pos') || [data.xpos[1 * 3], data.xpos[1 * 3 + 1], data.xpos[1 * 3 + 2]];
    let com = mjPosToThree(comMj[0], comMj[1], comMj[2]);
    const injFootBody = bodies[`foot_${injuredSide}`];
    let cop = injFootBody
      ? [Number(injFootBody.pos[0].toFixed(4)), 0, Number(injFootBody.pos[2].toFixed(4))]
      : [0, 0, 0];

    if (blendRef && blendWeight > 0 && bodies.pelvis) {
      const w = blendWeight * blendWeight * (3 - 2 * blendWeight);
      const dx = (blendRef[0] - bodies.pelvis.pos[0]) * w;
      const dy = (blendRef[1] - bodies.pelvis.pos[1]) * w;
      const dz = (blendRef[2] - bodies.pelvis.pos[2]) * w;
      for (const bName of Object.keys(bodies)) {
        const bp = bodies[bName].pos;
        bodies[bName].pos = [
          Number((bp[0] + dx).toFixed(4)),
          Number((bp[1] + dy).toFixed(4)),
          Number((bp[2] + dz).toFixed(4))
        ];
      }
      com = [Number((com[0] + dx).toFixed(4)), Number((com[1] + dy).toFixed(4)), Number((com[2] + dz).toFixed(4))];
      cop = [Number((cop[0] + dx).toFixed(4)), 0, Number((cop[2] + dz).toFixed(4))];
    }

    return {
      tReal: Number(tRealQuery.toFixed(4)),
      tRelIcMs: Number(((tRealQuery - tIC) * 1000).toFixed(1)),
      bodies,
      grfVecL: [0, 0, 0],
      grfVecR: [0, 0, 0],
      com,
      cop,
      mode: modeTag
    };
  };

  const fullPose3d = assembleFullPose3d({
    kinematics,
    rawSamples,
    tIC,
    tStart,
    tEnd,
    evalKinematicPose: evalMuJoCoKinematicPose
  });
  const contactWindowMs = [Number(((tStart - tIC) * 1000).toFixed(1)), Number(((tEnd - tIC) * 1000).toFixed(1))];

  return formatSimulationOutput('mujoco-wasm', dt, rawSamples, fullPose3d, contactWindowMs);
}

// ============================================================================
// 7. ANALYTICAL FALLBACK SOLVER (ONLY WHEN WASM FAILS)
// ============================================================================

/**
 * Pure-JS fallback biomechanics solver invoked ONLY if MuJoCo WASM fails to load/compile.
 * Preserves the exact output contract and coordinate transforms of `runPhysicsSimulation`.
 */
export function computeAnalyticalFallback(kinematics = {}, params = {}) {
  const anthro = computeWinterAnthropometrics(params);
  const surface = resolveSurface(params.surface);
  const bwN = anthro.massKg * GRAVITY;
  const injuredSide = String(params.injuredSide || 'left').toLowerCase().startsWith('r') ? 'r' : 'l';
  const degToRad = toRadMultiplier(kinematics);

  const { tIC, tStart, tEnd } = computeLandingWindow(kinematics);
  const dt = 0.002;
  const totalSteps = Math.max(20, Math.round(Math.max(0.30, tEnd - tStart) / dt));
  const rawSamples = [];

  const qFromAxisAngle = (ax, ay, az, angle) => {
    const h = 0.5 * angle;
    const s = Math.sin(h);
    return [ax * s, ay * s, az * s, Math.cos(h)];
  };
  const qMul = (a, b) => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
  ];
  const rotateVec = (v, q) => {
    const ix = q[3] * v[0] + q[1] * v[2] - q[2] * v[1];
    const iy = q[3] * v[1] + q[2] * v[0] - q[0] * v[2];
    const iz = q[3] * v[2] + q[0] * v[1] - q[1] * v[0];
    const iw = -q[0] * v[0] - q[1] * v[1] - q[2] * v[2];
    return [
      ix * q[3] + iw * -q[0] + iy * -q[2] - iz * -q[1],
      iy * q[3] + iw * -q[1] + iz * -q[0] - ix * -q[2],
      iz * q[3] + iw * -q[2] + ix * -q[1] - iy * -q[0]
    ];
  };

  const buildFkBodiesAndCom = (tRealQuery, flightLiftM, isPostFall) => {
    const trg = sampleKinematicTargets(kinematics, tRealQuery, degToRad);
    const tRel = (tRealQuery - tIC) * 1000;
    const squatSink = tRel >= 0 && !isPostFall ? 0.14 * Math.sin(Math.min(Math.PI / 2, tRel / 180)) : 0;
    const pelvisY = Math.max(0.55, anthro.lThigh + anthro.lShank + anthro.hAnkle - squatSink + flightLiftM - 0.04);

    const buildSide = (side) => {
      const sideSign = side === 'l' ? -1 : 1;
      const hipPos = [0, pelvisY - 0.045, sideSign * anthro.hipHalfW];
      const qHipFlex = qFromAxisAngle(0, 0, 1, trg[`hip_flex_${side}`]);
      const qHipAdd = qFromAxisAngle(1, 0, 0, side === 'l' ? -trg[`hip_add_${side}`] : trg[`hip_add_${side}`]);
      const qThigh = qMul(qHipFlex, qHipAdd);
      const kneeOffset = rotateVec([0, -anthro.lThigh, 0], qThigh);
      const kneePos = [hipPos[0] + kneeOffset[0], hipPos[1] + kneeOffset[1], hipPos[2] + kneeOffset[2]];

      const qKneeFlex = qFromAxisAngle(0, 0, -1, trg[`knee_flex_${side}`]);
      const qKneeValg = qFromAxisAngle(1, 0, 0, side === 'l' ? trg[`knee_valgus_${side}`] : -trg[`knee_valgus_${side}`]);
      const qShank = qMul(qThigh, qMul(qKneeFlex, qKneeValg));
      const ankleOffset = rotateVec([0, -anthro.lShank, 0], qShank);
      const anklePos = [kneePos[0] + ankleOffset[0], kneePos[1] + ankleOffset[1], kneePos[2] + ankleOffset[2]];

      const qAnkDf = qFromAxisAngle(0, 0, 1, trg[`ankle_df_${side}`]);
      const qFoot = qMul(qShank, qAnkDf);

      return { hipPos, qThigh, kneePos, qShank, anklePos, qFoot };
    };

    const fkL = buildSide('l');
    const fkR = buildSide('r');
    const lowestAnkleY = Math.min(fkL.anklePos[1], fkR.anklePos[1]);
    const yShift = (anthro.hAnkle + flightLiftM) - lowestAnkleY;

    const shiftY = (p) => [Number(p[0].toFixed(4)), Number((p[1] + yShift).toFixed(4)), Number(p[2].toFixed(4))];
    const qTorso = qMul(qFromAxisAngle(0, 0, -1, trg.lumbar_flex), qFromAxisAngle(1, 0, 0, trg.lumbar_lat));

    const pelvisPos = shiftY([0, pelvisY, 0]);
    const comPos = [pelvisPos[0] + 0.02, pelvisPos[1] + 0.14, pelvisPos[2]];
    const injFk = injuredSide === 'l' ? fkL : fkR;
    const copPos = [Number(injFk.anklePos[0].toFixed(4)), 0, Number(injFk.anklePos[2].toFixed(4))];

    return {
      comPos,
      copPos,
      bodies: {
        pelvis: { pos: pelvisPos, quat: [0, 0, 0, 1] },
        torso: { pos: shiftY([0, pelvisY + anthro.pelvisH * 0.55, 0]), quat: qTorso },
        thigh_l: { pos: shiftY(fkL.hipPos), quat: fkL.qThigh },
        shank_l: { pos: shiftY(fkL.kneePos), quat: fkL.qShank },
        foot_l: { pos: shiftY(fkL.anklePos), quat: fkL.qFoot },
        thigh_r: { pos: shiftY(fkR.hipPos), quat: fkR.qThigh },
        shank_r: { pos: shiftY(fkR.kneePos), quat: fkR.qShank },
        foot_r: { pos: shiftY(fkR.anklePos), quat: fkR.qFoot }
      }
    };
  };

  for (let step = 0; step <= totalSteps; step++) {
    const tReal = tStart + step * dt;
    const tRelIcMs = (tReal - tIC) * 1000;
    const flightS = tRelIcMs < 0 ? Math.abs(tRelIcMs) / 1000 : 0;
    const dropOffset = tRelIcMs < 0 ? 0.5 * GRAVITY * flightS * flightS + 1.8 * flightS : 0;
    const fk = buildFkBodiesAndCom(tReal, dropOffset, false);
    const trg = sampleKinematicTargets(kinematics, tReal, degToRad);

    // Shimokochi (2012) impact pulse shape: URL lands faster (~36 ms) & taller (~5.0 BW) vs LFL (~65 ms, ~3.8 BW)
    const isUrl = trg.lumbar_flex < 0.05 && trg[`ankle_df_${injuredSide}`] > -0.35;
    const tPeakMs = (isUrl ? 36 : 62) / surface.complianceScale;
    const peakBW = (isUrl ? 4.9 : 3.7) * surface.complianceScale;

    let vGrfBW = 0;
    if (tRelIcMs >= 0) {
      const u = tRelIcMs / Math.max(15, tPeakMs);
      const impactPulse = peakBW * u * Math.exp(1 - u);
      const steadyBW = 1.05 * (1 - Math.exp(-tRelIcMs / 65));
      vGrfBW = Math.max(0, impactPulse + steadyBW * 0.45);
    }

    const apGrfBW = tRelIcMs >= 0 ? -0.24 * vGrfBW : 0;
    const mlGrfBW = tRelIcMs >= 0 ? 0.14 * vGrfBW * Math.sin(trg[`knee_valgus_${injuredSide}`] * 2 + 0.15) : 0;

    const bilateralScale = kinematics?.summary?.isBilateralLanding ? 0.56 : 0.85;
    const flexDispFb = Number(kinematics?.summary?.kneeFlexDispTotal ?? 30);
    const fbCushion = kinematics?.summary?.isBilateralLanding && flexDispFb >= 45 ? 0.78 : 1.0;

    const kinetics = computeJointKineticsStep({
      vGrfInjN: vGrfBW * bwN * bilateralScale * fbCushion,
      apGrfInjN: apGrfBW * bwN * bilateralScale * fbCushion,
      mlGrfInjN: mlGrfBW * bwN * bilateralScale * fbCushion,
      bwN,
      massKg: anthro.massKg,
      heightM: anthro.heightM,
      kneeFlexRad: trg[`knee_flex_${injuredSide}`],
      kneeFlexVelRadS: 0,
      kneeValgusRad: trg[`knee_valgus_${injuredSide}`],
      kneeRotRad: trg[`knee_rot_${injuredSide}`],
      ankleDfRad: trg[`ankle_df_${injuredSide}`],
      ankleInvRad: trg[`ankle_inv_${injuredSide}`],
      ankleRotRad: trg[`ankle_rot_${injuredSide}`],
      trunkInclRad: trg.lumbar_flex,
      rawKneeExtMomentNm: 0,
      rawKneeKamNm: 0,
      rawKneeItrNm: 0,
      rawAnkleErNm: 0,
      rawAnkleDfNm: 0,
      surface,
      shoeStiff: params.shoeStiff,
      ptsDeg: params.ptsDeg,
      mtdMm: params.mtdMm,
      directContact: Boolean(params.directContact),
      isImpactPhase: tRelIcMs >= 0
    });

    const grfInjVec = [Number((apGrfBW * bwN).toFixed(1)), Number((vGrfBW * bwN).toFixed(1)), Number((-mlGrfBW * bwN).toFixed(1))];
    const zeroVec = [0, 0, 0];

    rawSamples.push({
      tReal,
      tRelIcMs,
      vGRF_BW: Number(vGrfBW.toFixed(3)),
      apGRF_BW: Number(apGrfBW.toFixed(3)),
      mlGRF_BW: Number(mlGrfBW.toFixed(3)),
      ...kinetics,
      comPos: fk.comPos,
      copPos: fk.copPos,
      bodies: fk.bodies,
      grfVecL: injuredSide === 'l' ? grfInjVec : zeroVec,
      grfVecR: injuredSide === 'r' ? grfInjVec : zeroVec
    });
  }

  const fullPose3d = assembleFullPose3d({
    kinematics,
    rawSamples,
    tIC,
    tStart,
    tEnd,
    evalKinematicPose: (tRealQuery, liftM, modeTag) => {
      const fk = buildFkBodiesAndCom(tRealQuery, Math.max(0, liftM), modeTag === 'post-fall-hold');
      return {
        tReal: Number(tRealQuery.toFixed(4)),
        tRelIcMs: Number(((tRealQuery - tIC) * 1000).toFixed(1)),
        bodies: fk.bodies,
        grfVecL: [0, 0, 0],
        grfVecR: [0, 0, 0],
        com: fk.comPos,
        cop: fk.copPos,
        mode: modeTag
      };
    }
  });
  const contactWindowMs = [Number(((tStart - tIC) * 1000).toFixed(1)), Number(((tEnd - tIC) * 1000).toFixed(1))];

  return formatSimulationOutput('analytical-fallback', dt, rawSamples, fullPose3d, contactWindowMs);
}

// ============================================================================
// 8. FULL-DURATION POSE STITCHING, DOWNSAMPLING & OUTPUT PACKAGING
// ============================================================================

function assembleFullPose3d({ kinematics, rawSamples, tIC, tStart, tEnd, evalKinematicPose }) {
  const dynIdxs = downsampleIndices(rawSamples.length, 75);
  const dynPoses = dynIdxs.map((idx) => {
    const s = rawSamples[idx];
    return {
      tReal: Number(s.tReal.toFixed(4)),
      tRelIcMs: Number(s.tRelIcMs.toFixed(1)),
      bodies: s.bodies,
      grfVecL: s.grfVecL,
      grfVecR: s.grfVecR,
      com: s.comPos,
      cop: s.copPos,
      mode: 'mujoco-contact'
    };
  });

  const tArr = kinematics?.tRealSec;
  if (!Array.isArray(tArr) || tArr.length === 0 || typeof evalKinematicPose !== 'function') {
    return dynPoses;
  }

  const dynStartPelvis = rawSamples[0]?.bodies?.pelvis?.pos || null;
  const dynEndPelvis = rawSamples[rawSamples.length - 1]?.bodies?.pelvis?.pos || null;
  const reliable = kinematics.trackingReliable;
  const lifts = kinematics.ankleLiftM;
  const n = tArr.length;

  const icIdx = clamp(Number(kinematics?.events?.icIdx ?? 0), 0, n - 1);
  let firstValidPreTime = tArr[icIdx];
  for (let i = 0; i <= icIdx; i++) {
    if (!reliable || reliable[i] !== false) {
      firstValidPreTime = tArr[i];
      break;
    }
  }

  const outerPoses = [];
  let lastValidTime = tArr[icIdx];
  for (let i = 0; i < n; i++) {
    const tReal = Number(tArr[i]);
    const isOk = !reliable || reliable[i] !== false;
    if (tReal >= tStart - 0.005 && tReal <= tEnd + 0.005) {
      if (isOk) lastValidTime = tReal;
      continue;
    }

    let queryTime = tReal;
    let liftM = Number(lifts?.[i] ?? 0);
    let modeTag = 'kinematic';

    if (!isOk) {
      if (tReal < tStart) {
        queryTime = firstValidPreTime;
      } else {
        queryTime = lastValidTime;
        liftM = 0;
        modeTag = 'post-fall-hold';
      }
    } else {
      lastValidTime = tReal;
    }

    let blendRef = null;
    let blendWeight = 0;
    if (tReal < tStart && tStart - tReal <= 0.09) {
      blendRef = dynStartPelvis;
      blendWeight = 1 - (tStart - tReal) / 0.09;
    } else if (tReal > tEnd && tReal - tEnd <= 0.09) {
      blendRef = dynEndPelvis;
      blendWeight = 1 - (tReal - tEnd) / 0.09;
    }

    const pose = evalKinematicPose(queryTime, liftM, modeTag, blendRef, blendWeight);
    pose.tReal = Number(tReal.toFixed(4));
    pose.tRelIcMs = Number(((tReal - tIC) * 1000).toFixed(1));
    outerPoses.push(pose);
  }

  return [...outerPoses, ...dynPoses].sort((a, b) => a.tReal - b.tReal);
}

function downsampleIndices(total, targetCount) {
  if (total <= targetCount) return Array.from({ length: total }, (_, i) => i);
  const idxs = [];
  const step = (total - 1) / (targetCount - 1);
  for (let i = 0; i < targetCount; i++) {
    idxs.push(Math.round(i * step));
  }
  return idxs;
}

function formatSimulationOutput(engine, dtRaw, rawSamples, fullPose3d = null, contactWindowMs = null) {
  const chartIdxs = downsampleIndices(rawSamples.length, 115);
  const poseIdxs = downsampleIndices(rawSamples.length, 85);

  const timeReal = [];
  const tRelIcMs = [];
  const vGRF_BW = [];
  const apGRF_BW = [];
  const mlGRF_BW = [];
  const tfCompression_kN = [];
  const extKAM_Nm = [];
  const ats_N = [];
  const itr_Nm = [];
  const ankleErTorque_Nm = [];
  const ankleDfMoment_Nm = [];
  const comPos = [];
  const copPos = [];

  // 5-sample centered kernel (~10 ms at 500 Hz) to suppress discrete sphere-plane collision chatter
  const smoothKernel = (idx, field, digits) => {
    const weights = [0.12, 0.22, 0.32, 0.22, 0.12];
    const maxI = rawSamples.length - 1;
    let sum = 0;
    for (let k = -2; k <= 2; k++) {
      const si = Math.max(0, Math.min(maxI, idx + k));
      sum += weights[k + 2] * (rawSamples[si][field] || 0);
    }
    return Number(sum.toFixed(digits));
  };

  for (const idx of chartIdxs) {
    const s = rawSamples[idx];
    timeReal.push(Number(s.tReal.toFixed(4)));
    tRelIcMs.push(Number(s.tRelIcMs.toFixed(1)));
    vGRF_BW.push(smoothKernel(idx, 'vGRF_BW', 3));
    apGRF_BW.push(smoothKernel(idx, 'apGRF_BW', 3));
    mlGRF_BW.push(smoothKernel(idx, 'mlGRF_BW', 3));
    tfCompression_kN.push(smoothKernel(idx, 'tfCompression_kN', 3));
    extKAM_Nm.push(smoothKernel(idx, 'extKAM_Nm', 2));
    ats_N.push(smoothKernel(idx, 'ats_N', 1));
    itr_Nm.push(smoothKernel(idx, 'itr_Nm', 2));
    ankleErTorque_Nm.push(smoothKernel(idx, 'ankleErTorque_Nm', 2));
    ankleDfMoment_Nm.push(smoothKernel(idx, 'ankleDfMoment_Nm', 2));
    comPos.push(s.comPos);
    copPos.push(s.copPos);
  }

  const pose3d = Array.isArray(fullPose3d) && fullPose3d.length > 0
    ? fullPose3d
    : poseIdxs.map((idx) => {
        const s = rawSamples[idx];
        return {
          tReal: Number(s.tReal.toFixed(4)),
          tRelIcMs: Number(s.tRelIcMs.toFixed(1)),
          bodies: s.bodies,
          grfVecL: s.grfVecL,
          grfVecR: s.grfVecR,
          com: s.comPos,
          cop: s.copPos,
          mode: 'mujoco-contact'
        };
      });

  const dtReal = chartIdxs.length > 1
    ? Number(((timeReal[timeReal.length - 1] - timeReal[0]) / (chartIdxs.length - 1)).toFixed(5))
    : dtRaw;

  return {
    engine,
    dtReal,
    sampleCount: chartIdxs.length,
    timeReal,
    tRelIcMs,
    vGRF_BW,
    apGRF_BW,
    mlGRF_BW,
    tfCompression_kN,
    extKAM_Nm,
    ats_N,
    itr_Nm,
    ankleErTorque_Nm,
    ankleDfMoment_Nm,
    comPos,
    copPos,
    pose3d,
    contactWindowMs: contactWindowMs || [tRelIcMs[0] ?? -150, tRelIcMs[tRelIcMs.length - 1] ?? 450]
  };
}
