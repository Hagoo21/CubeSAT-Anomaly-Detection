import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ─── Scene Setup ───────────────────────────────────────────────────────────────

const container = document.getElementById("canvas-container");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.4;
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2c3e50);
scene.fog = new THREE.Fog(0x2c3e50, 10, 25);

const camera = new THREE.PerspectiveCamera(
  45,
  container.clientWidth / container.clientHeight,
  0.1,
  100
);
camera.position.set(2.2, 1.8, 2.2);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 1.2;
controls.maxDistance = 6;
controls.target.set(0, 0.45, 0);
controls.update();

// ─── Lighting ──────────────────────────────────────────────────────────────────

scene.add(new THREE.AmbientLight(0x8899aa, 0.8));

const spotLight = new THREE.SpotLight(0xffffff, 25);
spotLight.position.set(3, 5, 2);
spotLight.castShadow = true;
spotLight.shadow.mapSize.set(1024, 1024);
spotLight.shadow.bias = -0.001;
spotLight.angle = Math.PI / 5;
spotLight.penumbra = 0.5;
scene.add(spotLight);

const fillLight = new THREE.DirectionalLight(0x6688aa, 0.5);
fillLight.position.set(-2, 2, -1);
scene.add(fillLight);

const backLight = new THREE.DirectionalLight(0x445566, 0.3);
backLight.position.set(0, 1, -3);
scene.add(backLight);

// ─── Ground ────────────────────────────────────────────────────────────────────

const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(15, 15),
  new THREE.MeshStandardMaterial({ color: 0x354050, roughness: 0.9 })
);
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.01;
ground.receiveShadow = true;
scene.add(ground);

const grid = new THREE.GridHelper(6, 20, 0x3d5060, 0x3d5060);
grid.material.opacity = 0.3;
grid.material.transparent = true;
scene.add(grid);

// ─── ESAT Model (matched to reference photos) ─────────────────────────────────

const SIZE = 1.0;   // CubeSat is ~1 unit in scene
const HALF = SIZE / 2;
const RAIL = 0.04;  // Rail cross-section width
const RAIL_H = RAIL;

const esatGroup = new THREE.Group();
scene.add(esatGroup);

// ── Materials ──

const aluminumMat = new THREE.MeshStandardMaterial({
  color: 0xcccdd0, metalness: 0.85, roughness: 0.2,
});
const aluminumDark = new THREE.MeshStandardMaterial({
  color: 0xa8aab0, metalness: 0.7, roughness: 0.3,
});
const pcbGreenMat = new THREE.MeshStandardMaterial({
  color: 0x1a7a32, metalness: 0.05, roughness: 0.65,
  side: THREE.DoubleSide,
});
const pcbDarkGreenMat = new THREE.MeshStandardMaterial({
  color: 0x0f5c22, metalness: 0.05, roughness: 0.7,
  side: THREE.DoubleSide,
});
const wheelMat = new THREE.MeshStandardMaterial({
  color: 0xc0c2c8, metalness: 0.92, roughness: 0.1,
});
const blackMat = new THREE.MeshStandardMaterial({
  color: 0x1a1a1e, metalness: 0.2, roughness: 0.6,
});
const chipBlackMat = new THREE.MeshStandardMaterial({
  color: 0x1e1e22, metalness: 0.4, roughness: 0.4,
});
const chipSilverMat = new THREE.MeshStandardMaterial({
  color: 0x999a9e, metalness: 0.7, roughness: 0.3,
});
const connWhiteMat = new THREE.MeshStandardMaterial({
  color: 0xe8e8e8, metalness: 0.1, roughness: 0.5,
});
const connBlackMat = new THREE.MeshStandardMaterial({
  color: 0x222225, metalness: 0.3, roughness: 0.4,
});
const goldMat = new THREE.MeshStandardMaterial({
  color: 0xc8a832, metalness: 0.8, roughness: 0.3,
});

// ── Frame Rails (aluminum skeleton) ──

// 4 vertical corner rails
const vRailGeo = new THREE.BoxGeometry(RAIL, SIZE, RAIL);
const corners = [
  [-HALF + RAIL/2, HALF, -HALF + RAIL/2],
  [ HALF - RAIL/2, HALF, -HALF + RAIL/2],
  [-HALF + RAIL/2, HALF,  HALF - RAIL/2],
  [ HALF - RAIL/2, HALF,  HALF - RAIL/2],
];
for (const [x, y, z] of corners) {
  const rail = new THREE.Mesh(vRailGeo, aluminumMat);
  rail.position.set(x, y, z);
  rail.castShadow = true;
  esatGroup.add(rail);
}

// Horizontal rails (top and bottom)
const hRailX = new THREE.BoxGeometry(SIZE - RAIL * 2, RAIL_H, RAIL);
const hRailZ = new THREE.BoxGeometry(RAIL, RAIL_H, SIZE - RAIL * 2);
for (const y of [RAIL_H / 2, SIZE - RAIL_H / 2]) {
  for (const z of [-HALF + RAIL/2, HALF - RAIL/2]) {
    const r = new THREE.Mesh(hRailX, aluminumMat);
    r.position.set(0, y, z);
    r.castShadow = true;
    esatGroup.add(r);
  }
  for (const x of [-HALF + RAIL/2, HALF - RAIL/2]) {
    const r = new THREE.Mesh(hRailZ, aluminumMat);
    r.position.set(x, y, 0);
    r.castShadow = true;
    esatGroup.add(r);
  }
}

// Corner screws (small cylinders at frame corners, visible in photos)
const screwGeo = new THREE.CylinderGeometry(0.015, 0.015, 0.01, 8);
const screwMat = new THREE.MeshStandardMaterial({ color: 0x888890, metalness: 0.9, roughness: 0.2 });
for (const [x, _, z] of corners) {
  for (const y of [0.005, SIZE - 0.005]) {
    const screw = new THREE.Mesh(screwGeo, screwMat);
    screw.position.set(x, y, z);
    esatGroup.add(screw);
  }
}

// ── Side Panels (from reference photos) ──
// Two adjacent faces: solar panels (dark blue, opaque)
// Other two faces: glass/acrylic panels (transparent, see internals)

const panelThick = 0.008;
const panelInset = RAIL; // inset from outer edge to sit inside rails
const panelH = SIZE - RAIL * 2;
const panelW = SIZE - RAIL * 2;

// Solar panel material — dark blue/black with slight sheen
const solarPanelMat = new THREE.MeshStandardMaterial({
  color: 0x101828,
  metalness: 0.4,
  roughness: 0.35,
});

// Glass panel material — transparent with slight tint
const glassPanelMat = new THREE.MeshStandardMaterial({
  color: 0xc8dde8,
  metalness: 0.05,
  roughness: 0.05,
  transparent: true,
  opacity: 0.18,
  side: THREE.DoubleSide,
});

// Glass edge highlight (subtle frame around glass)
const glassEdgeMat = new THREE.MeshStandardMaterial({
  color: 0xb0b8c0,
  metalness: 0.6,
  roughness: 0.3,
});

// --- Solar Panel 1: Right face (+X) ---
const solarGeoX = new THREE.BoxGeometry(panelThick, panelH, panelW);
const solar1 = new THREE.Mesh(solarGeoX, solarPanelMat);
solar1.position.set(HALF - panelInset + panelThick / 2, SIZE / 2, 0);
solar1.castShadow = true;
esatGroup.add(solar1);

// Solar cell grid lines on right face
const gridLineMat = new THREE.MeshStandardMaterial({
  color: 0x2a3a55,
  metalness: 0.3,
  roughness: 0.4,
});
// Horizontal grid lines
for (let i = 1; i < 6; i++) {
  const line = new THREE.Mesh(
    new THREE.BoxGeometry(panelThick + 0.001, 0.004, panelW * 0.92),
    gridLineMat
  );
  line.position.set(
    HALF - panelInset + panelThick / 2 + 0.001,
    RAIL + (i / 6) * panelH,
    0
  );
  esatGroup.add(line);
}
// Vertical grid lines
for (let i = 1; i < 4; i++) {
  const line = new THREE.Mesh(
    new THREE.BoxGeometry(panelThick + 0.001, panelH * 0.92, 0.004),
    gridLineMat
  );
  line.position.set(
    HALF - panelInset + panelThick / 2 + 0.001,
    SIZE / 2,
    -panelW / 2 + (i / 4) * panelW
  );
  esatGroup.add(line);
}

// --- Solar Panel 2: Front face (-Z), adjacent to right ---
const solarGeoZ = new THREE.BoxGeometry(panelW, panelH, panelThick);
const solar2 = new THREE.Mesh(solarGeoZ, solarPanelMat);
solar2.position.set(0, SIZE / 2, -HALF + panelInset - panelThick / 2);
solar2.castShadow = true;
esatGroup.add(solar2);

// Solar cell grid lines on front face
for (let i = 1; i < 6; i++) {
  const line = new THREE.Mesh(
    new THREE.BoxGeometry(panelW * 0.92, 0.004, panelThick + 0.001),
    gridLineMat
  );
  line.position.set(
    0,
    RAIL + (i / 6) * panelH,
    -HALF + panelInset - panelThick / 2 - 0.001
  );
  esatGroup.add(line);
}
for (let i = 1; i < 4; i++) {
  const line = new THREE.Mesh(
    new THREE.BoxGeometry(0.004, panelH * 0.92, panelThick + 0.001),
    gridLineMat
  );
  line.position.set(
    -panelW / 2 + (i / 4) * panelW,
    SIZE / 2,
    -HALF + panelInset - panelThick / 2 - 0.001
  );
  esatGroup.add(line);
}

// --- Glass Panel 1: Left face (-X) ---
const glassGeoX = new THREE.BoxGeometry(panelThick, panelH, panelW);
const glass1 = new THREE.Mesh(glassGeoX, glassPanelMat);
glass1.position.set(-HALF + panelInset - panelThick / 2, SIZE / 2, 0);
esatGroup.add(glass1);

// Thin aluminum edge frame around left glass
const edgeW = 0.012;
const edgeGeoH = new THREE.BoxGeometry(panelThick + 0.002, edgeW, panelW);
const edgeGeoV = new THREE.BoxGeometry(panelThick + 0.002, panelH, edgeW);
for (const yOff of [RAIL + edgeW / 2, SIZE - RAIL - edgeW / 2]) {
  const edge = new THREE.Mesh(edgeGeoH, glassEdgeMat);
  edge.position.set(-HALF + panelInset - panelThick / 2, yOff, 0);
  esatGroup.add(edge);
}
for (const zOff of [-panelW / 2 + edgeW / 2, panelW / 2 - edgeW / 2]) {
  const edge = new THREE.Mesh(edgeGeoV, glassEdgeMat);
  edge.position.set(-HALF + panelInset - panelThick / 2, SIZE / 2, zOff);
  esatGroup.add(edge);
}

// --- Glass Panel 2: Back face (+Z) ---
const glassGeoZ = new THREE.BoxGeometry(panelW, panelH, panelThick);
const glass2 = new THREE.Mesh(glassGeoZ, glassPanelMat);
glass2.position.set(0, SIZE / 2, HALF - panelInset + panelThick / 2);
esatGroup.add(glass2);

// Thin aluminum edge frame around back glass
const edgeGeoH2 = new THREE.BoxGeometry(panelW, edgeW, panelThick + 0.002);
const edgeGeoV2 = new THREE.BoxGeometry(edgeW, panelH, panelThick + 0.002);
for (const yOff of [RAIL + edgeW / 2, SIZE - RAIL - edgeW / 2]) {
  const edge = new THREE.Mesh(edgeGeoH2, glassEdgeMat);
  edge.position.set(0, yOff, HALF - panelInset + panelThick / 2);
  esatGroup.add(edge);
}
for (const xOff of [-panelW / 2 + edgeW / 2, panelW / 2 - edgeW / 2]) {
  const edge = new THREE.Mesh(edgeGeoV2, glassEdgeMat);
  edge.position.set(xOff, SIZE / 2, HALF - panelInset + panelThick / 2);
  esatGroup.add(edge);
}

// --- Glass Panel 3: Top face (+Y) ---
const glassTopGeo = new THREE.BoxGeometry(panelW, panelThick, panelW);
const glassTop = new THREE.Mesh(glassTopGeo, glassPanelMat);
glassTop.position.set(0, SIZE - RAIL + panelThick / 2, 0);
esatGroup.add(glassTop);

// Aluminum edge frame around top glass
const topEdgeX = new THREE.BoxGeometry(panelW, panelThick + 0.002, edgeW);
const topEdgeZ = new THREE.BoxGeometry(edgeW, panelThick + 0.002, panelW);
for (const z of [-panelW / 2 + edgeW / 2, panelW / 2 - edgeW / 2]) {
  const edge = new THREE.Mesh(topEdgeX, glassEdgeMat);
  edge.position.set(0, SIZE - RAIL + panelThick / 2, z);
  esatGroup.add(edge);
}
for (const x of [-panelW / 2 + edgeW / 2, panelW / 2 - edgeW / 2]) {
  const edge = new THREE.Mesh(topEdgeZ, glassEdgeMat);
  edge.position.set(x, SIZE - RAIL + panelThick / 2, 0);
  esatGroup.add(edge);
}

// ── PCB Boards ──
// Bottom to top: BM, EPS, OBC, ADCS (matched to reference photos)

const pcbThick = 0.012;
const pcbW = SIZE * 0.88;
const pcbGeo = new THREE.BoxGeometry(pcbW, pcbThick, pcbW);
const topY = (bY) => bY + pcbThick / 2 + 0.001; // shorthand: just above board surface

// Board heights (inside the frame)
const boardY = {
  bm:   RAIL_H + 0.02,
  eps:  RAIL_H + 0.02 + SIZE * 0.2,
  obc:  RAIL_H + 0.02 + SIZE * 0.42,
  adcs: RAIL_H + 0.02 + SIZE * 0.64,
};

// ── BM Board (bottom) — ref: BM_v.1.6 ──
// Large IC center-left, smaller IC below, 2 SMA connectors top-right,
// long header bottom edge, short header right side
const bmBoard = new THREE.Mesh(pcbGeo, pcbGreenMat);
bmBoard.position.set(0, boardY.bm, 0);
bmBoard.castShadow = true;
esatGroup.add(bmBoard);

// BM: Large black IC (center-left)
const bmIcMain = new THREE.Mesh(
  new THREE.BoxGeometry(0.07, 0.01, 0.05),
  chipBlackMat
);
bmIcMain.position.set(-0.08, topY(boardY.bm) + 0.005, 0.02);
esatGroup.add(bmIcMain);

// BM: Medium black IC (below the large one)
const bmIcMed = new THREE.Mesh(
  new THREE.BoxGeometry(0.055, 0.008, 0.04),
  chipBlackMat
);
bmIcMed.position.set(-0.06, topY(boardY.bm) + 0.004, 0.14);
esatGroup.add(bmIcMed);

// BM: Small IC (lower left area)
const bmIcSmall = new THREE.Mesh(
  new THREE.BoxGeometry(0.03, 0.007, 0.025),
  chipBlackMat
);
bmIcSmall.position.set(-0.18, topY(boardY.bm) + 0.003, -0.05);
esatGroup.add(bmIcSmall);

// BM: Two SMA/coax connectors (top-right, silver base + gold pin)
const smaBaseGeo = new THREE.CylinderGeometry(0.022, 0.022, 0.022, 12);
const smaGoldGeo = new THREE.CylinderGeometry(0.005, 0.005, 0.028, 8);
for (const xOff of [0.14, 0.24]) {
  const base = new THREE.Mesh(smaBaseGeo, chipSilverMat);
  base.position.set(xOff, topY(boardY.bm) + 0.011, -pcbW * 0.32);
  esatGroup.add(base);
  const pin = new THREE.Mesh(smaGoldGeo, goldMat);
  pin.position.set(xOff, topY(boardY.bm) + 0.024, -pcbW * 0.32);
  esatGroup.add(pin);
}

// BM: Long black header strip along bottom edge (+Z)
const bmHeaderBottom = new THREE.Mesh(
  new THREE.BoxGeometry(pcbW * 0.75, 0.022, 0.035),
  connBlackMat
);
bmHeaderBottom.position.set(-0.02, topY(boardY.bm) + 0.011, pcbW * 0.42);
esatGroup.add(bmHeaderBottom);

// BM: Shorter header strip along right edge (+X)
const bmHeaderRight = new THREE.Mesh(
  new THREE.BoxGeometry(0.035, 0.022, pcbW * 0.35),
  connBlackMat
);
bmHeaderRight.position.set(pcbW * 0.42, topY(boardY.bm) + 0.011, 0.08);
esatGroup.add(bmHeaderRight);

// BM: A few tiny surface-mount passives
for (const [x, z] of [[0.05, 0.08], [0.12, 0.1], [-0.2, 0.18], [0.0, -0.12], [0.18, 0.0]]) {
  const smd = new THREE.Mesh(
    new THREE.BoxGeometry(0.012, 0.005, 0.008),
    chipBlackMat
  );
  smd.position.set(x, topY(boardY.bm) + 0.002, z);
  esatGroup.add(smd);
}

// ── EPS Board — ref: EPS_v.1.4 ──
// Large IC top-center, green terminal blocks on left edge, many small caps,
// header strips on bottom and right, dense layout
const epsBoard = new THREE.Mesh(pcbGeo, pcbGreenMat);
epsBoard.position.set(0, boardY.eps, 0);
epsBoard.castShadow = true;
esatGroup.add(epsBoard);

// EPS: Main large IC (top-center, power controller)
const epsIcMain = new THREE.Mesh(
  new THREE.BoxGeometry(0.06, 0.01, 0.06),
  chipBlackMat
);
epsIcMain.position.set(0.02, topY(boardY.eps) + 0.005, -0.1);
esatGroup.add(epsIcMain);

// EPS: Secondary IC
const epsIc2 = new THREE.Mesh(
  new THREE.BoxGeometry(0.045, 0.008, 0.035),
  chipBlackMat
);
epsIc2.position.set(-0.12, topY(boardY.eps) + 0.004, -0.08);
esatGroup.add(epsIc2);

// EPS: Green terminal block connectors on left edge (-X)
const epsTermMat = new THREE.MeshStandardMaterial({
  color: 0x2a9d3e, metalness: 0.1, roughness: 0.5,
});
for (const z of [-0.08, 0.04, 0.14]) {
  const term = new THREE.Mesh(
    new THREE.BoxGeometry(0.035, 0.028, 0.028),
    epsTermMat
  );
  term.position.set(-pcbW * 0.43, topY(boardY.eps) + 0.014, z);
  esatGroup.add(term);
}

// EPS: Inductors (silver toroids — power supply inductors)
const inductorGeo = new THREE.TorusGeometry(0.018, 0.007, 8, 12);
for (const [x, z] of [[-0.1, 0.12], [0.12, 0.05], [0.18, -0.08]]) {
  const ind = new THREE.Mesh(inductorGeo, chipSilverMat);
  ind.rotation.x = Math.PI / 2;
  ind.position.set(x, topY(boardY.eps) + 0.01, z);
  esatGroup.add(ind);
}

// EPS: Dense capacitors (deterministic positions, not random)
const capPositions = [
  [0.05, -0.18], [-0.05, -0.2], [0.15, -0.18], [0.22, -0.05],
  [0.22, 0.1], [-0.18, 0.0], [-0.2, 0.2], [0.0, 0.08],
  [0.1, 0.2], [-0.12, 0.22], [0.06, 0.15], [-0.04, 0.0],
];
for (let i = 0; i < capPositions.length; i++) {
  const [x, z] = capPositions[i];
  const isSilver = i % 4 === 0;
  const cap = new THREE.Mesh(
    new THREE.BoxGeometry(0.013, 0.01, 0.009),
    isSilver ? chipSilverMat : chipBlackMat
  );
  cap.position.set(x, topY(boardY.eps) + 0.005, z);
  esatGroup.add(cap);
}

// EPS: Header strip along bottom edge (+Z)
const epsHeaderBottom = new THREE.Mesh(
  new THREE.BoxGeometry(pcbW * 0.7, 0.022, 0.035),
  connBlackMat
);
epsHeaderBottom.position.set(0, topY(boardY.eps) + 0.011, pcbW * 0.42);
esatGroup.add(epsHeaderBottom);

// EPS: Header strip along right edge (+X)
const epsHeaderRight = new THREE.Mesh(
  new THREE.BoxGeometry(0.035, 0.022, pcbW * 0.4),
  connBlackMat
);
epsHeaderRight.position.set(pcbW * 0.42, topY(boardY.eps) + 0.011, 0.0);
esatGroup.add(epsHeaderRight);

// ── OBC Board — ref: OBC_v.1.4 ──
// Large square processor IC center, white USB connector top-left,
// black header top-right, RF shield can on left, small components
const obcBoard = new THREE.Mesh(pcbGeo, pcbDarkGreenMat);
obcBoard.position.set(0, boardY.obc, 0);
obcBoard.castShadow = true;
esatGroup.add(obcBoard);

// OBC: Large square processor IC (center, prominent)
const cpuGeo = new THREE.BoxGeometry(0.1, 0.012, 0.1);
const cpu = new THREE.Mesh(cpuGeo, chipBlackMat);
cpu.position.set(0.03, topY(boardY.obc) + 0.006, 0.0);
esatGroup.add(cpu);

// OBC: USB micro connector (white body, top-left, extending to board edge)
const usbBody = new THREE.Mesh(
  new THREE.BoxGeometry(0.035, 0.022, 0.055),
  connWhiteMat
);
usbBody.position.set(-pcbW * 0.38, topY(boardY.obc) + 0.011, -pcbW * 0.28);
esatGroup.add(usbBody);
// USB port opening
const usbPort = new THREE.Mesh(
  new THREE.BoxGeometry(0.022, 0.01, 0.04),
  chipBlackMat
);
usbPort.position.set(-pcbW * 0.38, topY(boardY.obc) + 0.018, -pcbW * 0.28);
esatGroup.add(usbPort);

// OBC: Black header strip (top-right, vertical)
const obcHeaderR = new THREE.Mesh(
  new THREE.BoxGeometry(0.035, 0.022, pcbW * 0.35),
  connBlackMat
);
obcHeaderR.position.set(pcbW * 0.4, topY(boardY.obc) + 0.011, -0.1);
esatGroup.add(obcHeaderR);

// OBC: RF shield can (metallic box, left side)
const rfShield = new THREE.Mesh(
  new THREE.BoxGeometry(0.06, 0.015, 0.05),
  chipSilverMat
);
rfShield.position.set(-0.2, topY(boardY.obc) + 0.007, 0.08);
esatGroup.add(rfShield);

// OBC: Small white connector (bottom-left)
const obcSmallConn = new THREE.Mesh(
  new THREE.BoxGeometry(0.025, 0.015, 0.02),
  connWhiteMat
);
obcSmallConn.position.set(-0.22, topY(boardY.obc) + 0.008, 0.22);
esatGroup.add(obcSmallConn);

// OBC: Smaller ICs around the processor
for (const [x, z, w, d] of [
  [0.18, 0.15, 0.035, 0.025],
  [-0.08, 0.2,  0.03,  0.02],
  [0.2, -0.12, 0.03,  0.025],
  [-0.15, -0.15, 0.025, 0.02],
]) {
  const ic = new THREE.Mesh(
    new THREE.BoxGeometry(w, 0.007, d),
    chipBlackMat
  );
  ic.position.set(x, topY(boardY.obc) + 0.003, z);
  esatGroup.add(ic);
}

// OBC: Header strip along bottom edge
const obcHeaderBottom = new THREE.Mesh(
  new THREE.BoxGeometry(pcbW * 0.5, 0.022, 0.035),
  connBlackMat
);
obcHeaderBottom.position.set(0.05, topY(boardY.obc) + 0.011, pcbW * 0.42);
esatGroup.add(obcHeaderBottom);

// ── ADCS Board (top) — ref: ADCS_v.2.2 ──
// Dominated by the reaction wheel; header strips on bottom and right edges
const adcsBoard = new THREE.Mesh(pcbGeo, pcbGreenMat);
adcsBoard.position.set(0, boardY.adcs, 0);
adcsBoard.castShadow = true;
esatGroup.add(adcsBoard);

// ADCS: Header strip along bottom edge (+Z)
const adcsHeaderBottom = new THREE.Mesh(
  new THREE.BoxGeometry(pcbW * 0.85, 0.02, 0.035),
  connBlackMat
);
adcsHeaderBottom.position.set(0, topY(boardY.adcs) + 0.01, pcbW * 0.42);
esatGroup.add(adcsHeaderBottom);

// ADCS: Header strip along right edge (+X)
const adcsHeaderRight = new THREE.Mesh(
  new THREE.BoxGeometry(0.035, 0.02, pcbW * 0.55),
  connBlackMat
);
adcsHeaderRight.position.set(pcbW * 0.42, topY(boardY.adcs) + 0.01, -0.02);
esatGroup.add(adcsHeaderRight);

// ADCS: Small corner IC (driver chip, top-left area)
const adcsIc = new THREE.Mesh(
  new THREE.BoxGeometry(0.03, 0.007, 0.025),
  chipBlackMat
);
adcsIc.position.set(-pcbW * 0.32, topY(boardY.adcs) + 0.003, -pcbW * 0.32);
esatGroup.add(adcsIc);

// ── Reaction Wheel (large silver disc on ADCS board) ──

const wheelGroup = new THREE.Group();
const wheelR = SIZE * 0.32;
const wheelH = SIZE * 0.06;

// Main disc
const wheelGeo = new THREE.CylinderGeometry(wheelR, wheelR, wheelH, 64);
const wheelDisc = new THREE.Mesh(wheelGeo, wheelMat);
wheelDisc.castShadow = true;
wheelGroup.add(wheelDisc);

// Slight bevel on top edge
const bevelGeo = new THREE.CylinderGeometry(wheelR * 1.02, wheelR, wheelH * 0.15, 64);
const bevel = new THREE.Mesh(bevelGeo, wheelMat);
bevel.position.y = wheelH * 0.42;
wheelGroup.add(bevel);

// Hub
const hubGeo = new THREE.CylinderGeometry(wheelR * 0.12, wheelR * 0.12, wheelH * 1.3, 16);
const hubMat2 = new THREE.MeshStandardMaterial({ color: 0x666670, metalness: 0.9, roughness: 0.15 });
wheelGroup.add(new THREE.Mesh(hubGeo, hubMat2));

// 5 mounting holes (dark circles visible on wheel in photo)
const holeGeo = new THREE.CylinderGeometry(0.012, 0.012, wheelH + 0.002, 8);
const holeMat = new THREE.MeshStandardMaterial({ color: 0x333338, metalness: 0.5, roughness: 0.5 });
for (let i = 0; i < 5; i++) {
  const angle = (i / 5) * Math.PI * 2;
  const hole = new THREE.Mesh(holeGeo, holeMat);
  hole.position.set(
    Math.cos(angle) * wheelR * 0.55,
    0,
    Math.sin(angle) * wheelR * 0.55
  );
  wheelGroup.add(hole);
}

wheelGroup.position.set(0, boardY.adcs + pcbThick / 2 + wheelH / 2 + 0.003, 0);
esatGroup.add(wheelGroup);

// ── Magnetorquer (black cylinder, visible inside frame in reference photos) ──
// Positioned between OBC and ADCS level, along the +X side, NOT clipping panels

const magR = SIZE * 0.05;
const magLen = SIZE * 0.6;
const magGeo = new THREE.CylinderGeometry(magR, magR, magLen, 16);

// Magnetorquer runs along Z axis, on the right side between boards
const magnetorquer = new THREE.Mesh(magGeo, blackMat);
magnetorquer.rotation.x = Math.PI / 2;  // lay along Z
magnetorquer.position.set(
  HALF - RAIL - panelThick - magR - 0.01,  // inside the solar panel
  (boardY.obc + boardY.adcs) / 2,           // between OBC and ADCS
  0
);
magnetorquer.castShadow = true;
esatGroup.add(magnetorquer);

// End caps (silver)
for (const zOff of [-magLen / 2, magLen / 2]) {
  const cap = new THREE.Mesh(
    new THREE.CylinderGeometry(magR * 1.05, magR * 1.05, 0.008, 16),
    chipSilverMat
  );
  cap.rotation.x = Math.PI / 2;
  cap.position.set(
    HALF - RAIL - panelThick - magR - 0.01,
    (boardY.obc + boardY.adcs) / 2,
    zOff
  );
  esatGroup.add(cap);
}

// ── LED Indicators ──

const ledR = SIZE * 0.015;
const ledGeo = new THREE.SphereGeometry(ledR, 8, 8);

const ledGreenMat = new THREE.MeshStandardMaterial({
  color: 0x00ff44, emissive: 0x00ff44, emissiveIntensity: 0.5,
});
const ledYellowMat = new THREE.MeshStandardMaterial({
  color: 0xffcc00, emissive: 0xffcc00, emissiveIntensity: 0.0,
});
const ledRedMat = new THREE.MeshStandardMaterial({
  color: 0xff2200, emissive: 0xff2200, emissiveIntensity: 0.0,
});

const ledBase = HALF - RAIL * 2;
const ledGreen = new THREE.Mesh(ledGeo, ledGreenMat);
ledGreen.position.set(-ledBase, boardY.adcs + 0.04, HALF - RAIL * 1.5);
esatGroup.add(ledGreen);

const ledYellow = new THREE.Mesh(ledGeo, ledYellowMat);
ledYellow.position.set(-ledBase + 0.05, boardY.adcs + 0.04, HALF - RAIL * 1.5);
esatGroup.add(ledYellow);

const ledRed = new THREE.Mesh(ledGeo, ledRedMat);
ledRed.position.set(-ledBase + 0.1, boardY.adcs + 0.04, HALF - RAIL * 1.5);
esatGroup.add(ledRed);

// ─── Terminal ──────────────────────────────────────────────────────────────────

const terminalEl = document.getElementById("terminal");
let lastLoggedCmdIdx = -1;

function termLog(text, cls = "info") {
  const line = document.createElement("div");
  line.className = "term-line";
  line.innerHTML = text;
  terminalEl.appendChild(line);
  terminalEl.scrollTop = terminalEl.scrollHeight;
}

function termClear() {
  terminalEl.innerHTML = "";
  lastLoggedCmdIdx = -1;
}

function termPrompt(text) {
  return `<span class="prompt">&gt;</span> ${text}`;
}

// Boot message
termLog(termPrompt(`<span class="sys">ESAT Telemetry Simulator initialized</span>`));
termLog(termPrompt(`<span class="info">Select a scenario to begin playback</span>`));

// ─── Audio Cues (Web Audio API) ──────────────────────────────────────────────

const audioCtx = new (window.AudioContext || window.webkitAudioContext)();

function playTone(freq, duration, startDelay = 0, type = "sine", vol = 0.15) {
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = type;
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(vol, audioCtx.currentTime + startDelay);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + startDelay + duration);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start(audioCtx.currentTime + startDelay);
  osc.stop(audioCtx.currentTime + startDelay + duration);
}

function sfxLiveOn() {
  playTone(660, 0.12, 0, "sine", 0.12);
  playTone(880, 0.18, 0.1, "sine", 0.12);
}

function sfxLiveOff() {
  playTone(880, 0.12, 0, "sine", 0.12);
  playTone(520, 0.22, 0.1, "sine", 0.12);
}

function sfxCommand() {
  playTone(1200, 0.06, 0, "square", 0.07);
  playTone(1600, 0.04, 0.06, "square", 0.05);
}

// ─── Graphs ────────────────────────────────────────────────────────────────────

const graphSlots = document.querySelectorAll(".graph-slot");
const DEFAULT_SIGNALS = ["wheel_speed", "wheel_duty_cycle", "magnetic_angle", "battery_soc"];

const graphs = Array.from(graphSlots).map((slot, i) => ({
  slot,
  select: slot.querySelector(".graph-select"),
  valueEl: slot.querySelector(".graph-value"),
  canvas: slot.querySelector("canvas"),
  ctx: slot.querySelector("canvas").getContext("2d"),
  signal: DEFAULT_SIGNALS[i] || "",
  // Zoom/pan state: null = auto-fit, otherwise { tMin, tMax, yMin, yMax }
  view: null,
}));

function populateGraphDropdowns() {
  const signals = scenarioData ? Object.keys(scenarioData.signals) : [];
  for (const g of graphs) {
    const prev = g.signal;
    g.select.innerHTML = "";
    for (const key of signals) {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = scenarioData.signals[key].label;
      g.select.appendChild(opt);
    }
    // Restore previous selection or use default
    if (signals.includes(prev)) {
      g.select.value = prev;
      g.signal = prev;
    } else if (signals.length > 0) {
      const idx = graphs.indexOf(g);
      g.signal = signals[Math.min(idx, signals.length - 1)];
      g.select.value = g.signal;
    }
  }
}

for (const g of graphs) {
  g.select.addEventListener("change", () => {
    g.signal = g.select.value;
    g.view = null; // reset zoom on signal change
    drawGraph(g);
  });
}

const GRAPH_COLORS = ["#1a73e8", "#e8710a", "#0d904f", "#c5221f"];
const GRAPH_PAD = { l: 50, r: 12, t: 10, b: 22 };

// Get the full (auto-fit) ranges for a graph
function getFullRange(g) {
  if (!scenarioData || !g.signal) return null;
  const frames = scenarioData.frames;
  if (frames.length === 0) return null;
  const sig = scenarioData.signals[g.signal];
  if (!sig) return null;

  if (liveMode && frames.length > 0) {
    // Live mode: 60s trailing window with dynamic y-axis from visible data
    const maxT = frames[frames.length - 1].t;
    const tMin = Math.max(0, maxT - 60);
    const tMax = maxT;
    // Compute y range from visible frames only
    let yMin = Infinity, yMax = -Infinity;
    for (const f of frames) {
      if (f.t < tMin) continue;
      const v = f[g.signal] ?? 0;
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
    if (!isFinite(yMin)) { yMin = sig.min; yMax = sig.max; }
    if (yMin === yMax) { yMin -= 1; yMax += 1; }
    const yPad = (yMax - yMin) * 0.08;
    return { tMin, tMax, yMin: yMin - yPad, yMax: yMax + yPad };
  }

  const maxT = frames[frames.length - 1].t;
  let yMin = sig.min, yMax = sig.max;
  if (yMin === yMax) { yMin -= 1; yMax += 1; }
  const yPad = (yMax - yMin) * 0.08;
  return { tMin: 0, tMax: maxT, yMin: yMin - yPad, yMax: yMax + yPad };
}

// Get the effective view (custom or auto-fit)
function getView(g) {
  return g.view || getFullRange(g);
}

// Convert pixel coords to data coords for a graph
function pxToData(g, px, py, w, h) {
  const v = getView(g);
  if (!v) return null;
  const pad = GRAPH_PAD;
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const t = v.tMin + ((px - pad.l) / pw) * (v.tMax - v.tMin);
  const val = v.yMax - ((py - pad.t) / ph) * (v.yMax - v.yMin);
  return { t, val };
}

// ─── Graph Zoom & Pan Interaction ──────────────────────────────────────────────

let graphDrag = null; // { graph, startX, startY, startView }

for (const g of graphs) {
  const canvas = g.canvas;

  // Scroll to zoom — Shift+scroll = Y-only, plain scroll = X-only, Ctrl+scroll = both
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!scenarioData || !g.signal) return;

    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const w = rect.width, h = rect.height;

    const v = getView(g);
    if (!v) return;
    const full = getFullRange(g);
    if (!full) return;

    // Zoom factor
    const delta = e.deltaY > 0 ? 1.15 : 1 / 1.15;

    // Where the mouse is in data-space (zoom center)
    const d = pxToData(g, mx, my, w, h);
    if (!d) return;

    const doX = !e.shiftKey;
    const doY = !!(e.shiftKey || e.ctrlKey);

    let { tMin, tMax, yMin, yMax } = v;

    if (doX) {
      const tRange = tMax - tMin;
      const newRange = tRange * delta;
      // Clamp so we don't zoom out past full range
      const clampedRange = Math.min(newRange, full.tMax - full.tMin);
      const frac = (d.t - tMin) / tRange;
      tMin = d.t - frac * clampedRange;
      tMax = d.t + (1 - frac) * clampedRange;
      // Clamp to full bounds
      if (tMin < full.tMin) { tMax += full.tMin - tMin; tMin = full.tMin; }
      if (tMax > full.tMax) { tMin -= tMax - full.tMax; tMax = full.tMax; }
      tMin = Math.max(tMin, full.tMin);
      tMax = Math.min(tMax, full.tMax);
    }

    if (doY) {
      const yRange = yMax - yMin;
      const newRange = yRange * delta;
      const clampedRange = Math.min(newRange, full.yMax - full.yMin);
      const frac = (yMax - d.val) / yRange;
      yMax = d.val + frac * clampedRange;
      yMin = d.val - (1 - frac) * clampedRange;
      if (yMin < full.yMin) { yMax += full.yMin - yMin; yMin = full.yMin; }
      if (yMax > full.yMax) { yMin -= yMax - full.yMax; yMax = full.yMax; }
      yMin = Math.max(yMin, full.yMin);
      yMax = Math.min(yMax, full.yMax);
    }

    // Check if effectively back to full range
    const eps = 0.001;
    const isFullX = Math.abs(tMin - full.tMin) < eps && Math.abs(tMax - full.tMax) < eps;
    const isFullY = Math.abs(yMin - full.yMin) < eps && Math.abs(yMax - full.yMax) < eps;
    g.view = (isFullX && isFullY) ? null : { tMin, tMax, yMin, yMax };

    drawGraph(g);
  }, { passive: false });

  // Middle-click or left-click drag to pan
  canvas.addEventListener("mousedown", (e) => {
    if (!scenarioData || !g.signal) return;
    // pan on left-click drag (only when zoomed) or middle button
    if ((e.button === 0 && g.view) || e.button === 1) {
      e.preventDefault();
      const v = getView(g);
      if (!v) return;
      graphDrag = {
        graph: g,
        startX: e.clientX,
        startY: e.clientY,
        startView: { ...v },
        w: canvas.getBoundingClientRect().width,
        h: canvas.getBoundingClientRect().height,
      };
      canvas.style.cursor = "grabbing";
    }
  });

  // Double-click to reset zoom
  canvas.addEventListener("dblclick", (e) => {
    e.preventDefault();
    g.view = null;
    drawGraph(g);
  });
}

document.addEventListener("mousemove", (e) => {
  if (!graphDrag) return;
  const g = graphDrag.graph;
  const full = getFullRange(g);
  if (!full) return;

  const pad = GRAPH_PAD;
  const pw = graphDrag.w - pad.l - pad.r;
  const ph = graphDrag.h - pad.t - pad.b;
  const sv = graphDrag.startView;

  const dx = e.clientX - graphDrag.startX;
  const dy = e.clientY - graphDrag.startY;

  const dtPerPx = (sv.tMax - sv.tMin) / pw;
  const dyPerPx = (sv.yMax - sv.yMin) / ph;

  let tMin = sv.tMin - dx * dtPerPx;
  let tMax = sv.tMax - dx * dtPerPx;
  let yMin = sv.yMin + dy * dyPerPx;
  let yMax = sv.yMax + dy * dyPerPx;

  // Clamp to full range
  if (tMin < full.tMin) { tMax += full.tMin - tMin; tMin = full.tMin; }
  if (tMax > full.tMax) { tMin -= tMax - full.tMax; tMax = full.tMax; }
  if (yMin < full.yMin) { yMax += full.yMin - yMin; yMin = full.yMin; }
  if (yMax > full.yMax) { yMin -= yMax - full.yMax; yMax = full.yMax; }

  tMin = Math.max(tMin, full.tMin);
  tMax = Math.min(tMax, full.tMax);
  yMin = Math.max(yMin, full.yMin);
  yMax = Math.min(yMax, full.yMax);

  g.view = { tMin, tMax, yMin, yMax };
  drawGraph(g);
});

document.addEventListener("mouseup", () => {
  if (graphDrag) {
    graphDrag.graph.canvas.style.cursor = "";
    graphDrag = null;
  }
});

// ─── Graph Drawing ─────────────────────────────────────────────────────────────

function drawGraph(g, now = currentTime) {
  const canvas = g.canvas;
  const wrap = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const w = wrap.clientWidth;
  const h = wrap.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = w + "px";
  canvas.style.height = h + "px";

  const ctx = g.ctx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = "#f8f9fa";
  ctx.fillRect(0, 0, w, h);

  if (!scenarioData || !g.signal) {
    g.valueEl.textContent = "--";
    return;
  }

  const frames = scenarioData.frames;
  const sig = scenarioData.signals[g.signal];
  if (!sig) return;

  const v = getView(g);
  if (!v) return;
  const { tMin, tMax, yMin, yMax } = v;

  const pad = GRAPH_PAD;
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  // Helper: data -> pixel
  const xOf = (t) => pad.l + ((t - tMin) / (tMax - tMin)) * pw;
  const yOf = (val) => pad.t + (1 - (val - yMin) / (yMax - yMin)) * ph;

  // Clip to plot area
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, pw, ph);
  ctx.clip();

  // Grid lines
  ctx.strokeStyle = "#e0e3e6";
  ctx.lineWidth = 0.5;
  const nGridY = 4;
  for (let i = 0; i <= nGridY; i++) {
    const y = pad.t + (i / nGridY) * ph;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
  }

  // In recording playback, only reveal data up to the current playhead.
  // In live mode, show everything (frames arrive in real-time).
  const drawLimit = liveMode ? Infinity : now;

  // Anomaly red-band highlights: draw semi-transparent red background
  // behind regions where anomaly is detected (WARNING or HIGH)
  if (frames.length > 0 && frames[0].anomaly_level !== undefined) {
    let bandStart = null;
    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (f.t > drawLimit) break;
      const level = f.anomaly_level || "NOMINAL";
      const isAnomaly = level === "WARNING" || level === "HIGH";

      if (isAnomaly && bandStart === null) {
        bandStart = f.t;
      } else if (!isAnomaly && bandStart !== null) {
        const x1 = xOf(bandStart);
        const x2 = xOf(frames[i - 1].t);
        ctx.fillStyle = "rgba(217, 48, 37, 0.15)";
        ctx.fillRect(x1, pad.t, x2 - x1, ph);
        bandStart = null;
      }
    }
    // Close open band at drawLimit
    if (bandStart !== null) {
      const x1 = xOf(bandStart);
      const x2 = xOf(Math.min(drawLimit, frames[frames.length - 1].t));
      ctx.fillStyle = "rgba(217, 48, 37, 0.15)";
      ctx.fillRect(x1, pad.t, x2 - x1, ph);
    }
  }

  // Manual-anomaly purple-band highlights
  if (frames.length > 0) {
    let bandStart = null;
    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (f.t > drawLimit) break;
      const isManual = f.manual_anomaly === true;

      if (isManual && bandStart === null) {
        bandStart = f.t;
      } else if (!isManual && bandStart !== null) {
        const x1 = xOf(bandStart);
        const x2 = xOf(frames[i - 1].t);
        ctx.fillStyle = "rgba(147, 51, 234, 0.18)";
        ctx.fillRect(x1, pad.t, x2 - x1, ph);
        bandStart = null;
      }
    }
    if (bandStart !== null) {
      const x1 = xOf(bandStart);
      const x2 = xOf(Math.min(drawLimit, frames[frames.length - 1].t));
      ctx.fillStyle = "rgba(147, 51, 234, 0.18)";
      ctx.fillRect(x1, pad.t, x2 - x1, ph);
    }
  }

  // Draw data line (only up to drawLimit)
  const gIdx = graphs.indexOf(g);
  ctx.strokeStyle = GRAPH_COLORS[gIdx % GRAPH_COLORS.length];
  ctx.lineWidth = 1.5;
  ctx.lineJoin = "round";
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (f.t > drawLimit) break;
    const x = xOf(f.t);
    const val = f[g.signal] ?? 0;
    const y = yOf(val);
    if (!started) { ctx.moveTo(x, y); started = true; }
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Command markers (only up to drawLimit)
  if (scenarioData.commands) {
    ctx.fillStyle = "rgba(249, 226, 175, 0.7)";
    for (const cmd of scenarioData.commands) {
      if (cmd.t < tMin || cmd.t > tMax) continue;
      if (cmd.t > drawLimit) continue;
      const cx = xOf(cmd.t);
      ctx.beginPath();
      ctx.moveTo(cx, pad.t);
      ctx.lineTo(cx + 5, pad.t + 10);
      ctx.lineTo(cx - 5, pad.t + 10);
      ctx.fill();
    }
  }

  // Playhead
  if (now !== undefined && now >= tMin && now <= tMax) {
    const px = xOf(now);
    ctx.strokeStyle = "rgba(220, 40, 40, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(px, pad.t);
    ctx.lineTo(px, pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    const frame = getFrameAt(now);
    if (frame) {
      const val = frame[g.signal] ?? 0;
      ctx.fillStyle = GRAPH_COLORS[gIdx % GRAPH_COLORS.length];
      ctx.beginPath();
      ctx.arc(px, yOf(val), 4, 0, Math.PI * 2);
      ctx.fill();
      g.valueEl.textContent = val.toFixed(2);
    }
  } else {
    // Still show current value even if playhead out of view
    const frame = getFrameAt(now);
    if (frame) g.valueEl.textContent = (frame[g.signal] ?? 0).toFixed(2);
  }

  ctx.restore(); // un-clip

  // Y-axis labels (outside clip)
  ctx.fillStyle = "#888";
  ctx.font = "11px Consolas, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= nGridY; i++) {
    const val = yMax - (i / nGridY) * (yMax - yMin);
    const y = pad.t + (i / nGridY) * ph;
    ctx.fillText(val.toFixed(1), pad.l - 5, y);
  }

  // Time labels
  ctx.font = "10px Consolas, monospace";
  ctx.fillStyle = "#888";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const nGridX = 4;
  for (let i = 0; i <= nGridX; i++) {
    const t = tMin + (i / nGridX) * (tMax - tMin);
    const x = pad.l + (i / nGridX) * pw;
    const m = Math.floor(t / 60);
    const s = Math.floor(t % 60);
    ctx.fillText(`${m}:${String(s).padStart(2, "0")}`, x, pad.t + ph + 5);
  }

  // Zoom indicator
  if (g.view) {
    ctx.fillStyle = "#bbb";
    ctx.font = "9px Segoe UI, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText("scroll: zoom | drag: pan | dblclick: reset", w - 4, 2);
  }
}

function drawAllGraphs() {
  for (const g of graphs) drawGraph(g, currentTime);
}

// ─── SHAP Tooltip ───────────────────────────────────────────────────────────

const shapTooltip = document.createElement("div");
shapTooltip.id = "shap-tooltip";
document.body.appendChild(shapTooltip);

let liveShapRegions = [];
let liveShapAccumulator = null; // { start_t, features: Map<name, {sum, count}> }

function findShapRegion(t) {
  const regions = scenarioData?.shap_regions || liveShapRegions;
  if (!regions || regions.length === 0) return null;
  for (const r of regions) {
    if (t >= r.start_t && t <= r.end_t) return r;
  }
  return null;
}

for (const g of graphs) {
  const canvas = g.canvas;

  canvas.addEventListener("mousemove", (e) => {
    if (!scenarioData || graphDrag) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const w = rect.width, h = rect.height;
    const d = pxToData(g, mx, 0, w, h);
    if (!d) { shapTooltip.style.display = "none"; return; }

    const region = findShapRegion(d.t);
    // In recording mode, hide tooltips for regions beyond the playhead
    if (region && !liveMode && region.start_t > currentTime) {
      shapTooltip.style.display = "none";
      return;
    }
    if (!region || !region.top_features || region.top_features.length === 0) {
      shapTooltip.style.display = "none";
      return;
    }

    const maxVal = region.top_features[0].value || 1;
    let html = `<div class="shap-title">Anomaly Contributors</div>`;
    html += `<div class="shap-time">${formatTime(region.start_t)} – ${formatTime(region.end_t)}</div>`;
    for (const feat of region.top_features) {
      const pct = Math.round((feat.value / maxVal) * 100);
      html += `<div class="shap-row">
        <span class="shap-name">${feat.name}</span>
        <div class="shap-bar-bg"><div class="shap-bar" style="width:${pct}%"></div></div>
        <span class="shap-val">${feat.value.toFixed(3)}</span>
      </div>`;
    }
    shapTooltip.innerHTML = html;
    shapTooltip.style.display = "block";

    let left = e.clientX + 15;
    let top = e.clientY - shapTooltip.offsetHeight - 10;
    if (left + shapTooltip.offsetWidth > window.innerWidth) left = e.clientX - shapTooltip.offsetWidth - 15;
    if (top < 0) top = e.clientY + 15;
    shapTooltip.style.left = left + "px";
    shapTooltip.style.top = top + "px";
  });

  canvas.addEventListener("mouseleave", () => {
    shapTooltip.style.display = "none";
  });
}

// ─── Telemetry State ───────────────────────────────────────────────────────────

let scenarioData = null;
let currentTime = 0;
let playing = false;
let playSpeed = 1;
const SPEEDS = [1, 2, 4, 8];
let speedIdx = 0;

// Live mode state
let liveMode = false;
let liveWs = null;
let liveFrames = [];          // rolling buffer, trimmed to ~5 min of data
let liveHz = 1;               // measured live frequency (updated dynamically)
let liveSignals = null;
let liveConnected = false;

// Recording state
let isRecording = false;
let recordedFrames = [];
let recordedCommands = [];
let recordingStartTime = 0;
let recordedShapRegions = [];
let recordingShapAccumulator = null;
let manualAnomalyActive = false;  // is the anomaly button currently toggled on
let hadManualAnomaly = false;     // was anomaly ever marked during this recording

const scenarioSelect = document.getElementById("scenario-select");
const playBtn = document.getElementById("play-btn");
const speedBtn = document.getElementById("speed-btn");
const timeline = document.getElementById("timeline");
const timeDisplay = document.getElementById("time-display");
const loading = document.getElementById("loading");
const freqBadge = document.getElementById("freq-badge");
const liveBtn = document.getElementById("live-btn");
const liveStatus = document.getElementById("live-status");
const recordBtn = document.getElementById("record-btn");
const stopRecordBtn = document.getElementById("stop-record-btn");
const deleteScenarioBtn = document.getElementById("delete-scenario-btn");
const anomalyMarkBtn = document.getElementById("anomaly-mark-btn");
const anomalyStatusEl = document.getElementById("anomaly-status");
const anomalyScoresEl = document.getElementById("anomaly-scores");

// ─── Anomaly Status ──────────────────────────────────────────────────────────

function updateAnomalyStatus(frame) {
  // Header status/scores removed — anomaly info is shown via red bands on graphs
}

// ─── Scenario Loading ──────────────────────────────────────────────────────────

const BASELINE_SCENARIOS = [
  "baseline_data_collection",
  "charging",
  "constantly_move_sun",
  "idle",
  "magnetorquers",
  "manual_ccw",
  "manual_clockwise",
  "move_sun_90",
  "reaction_wheel",
  "sunfollowing_incremental_90",
];

const ANOMALOUS_SCENARIOS = [
  { value: "anomalous_step_up_down_hold", label: "Anomalous Step Up Down Hold" },
  { value: "anomalous_step_up_dutycycle_hold", label: "Anomalous Step Up Dutycycle Hold" },
  { value: "example", label: "Example" },
  { value: "magnetorquers_anomaly_hold", label: "Magnetorquers Anomaly Hold" },
  { value: "obc_anomalies", label: "Obc Anomalies" },
  { value: "turntable_anomalies", label: "Turntable Anomalies" },
];

// Populate scenario dropdown with optgroups
const baselineGroup = scenarioSelect.querySelector('optgroup[label="Baseline"]');
const anomalousGroup = scenarioSelect.querySelector('optgroup[label="Anomalous"]');

for (const s of BASELINE_SCENARIOS) {
  const opt = document.createElement("option");
  opt.value = s;
  opt.textContent = s.replace(/_/g, " ");
  if (baselineGroup) baselineGroup.appendChild(opt);
  else scenarioSelect.appendChild(opt);
}

for (const s of ANOMALOUS_SCENARIOS) {
  const opt = document.createElement("option");
  opt.value = s.value;
  opt.textContent = s.label;
  if (anomalousGroup) anomalousGroup.appendChild(opt);
  else scenarioSelect.appendChild(opt);
}

scenarioSelect.addEventListener("change", async () => {
  const name = scenarioSelect.value;
  deleteScenarioBtn.style.display = name ? "inline-block" : "none";
  if (!name) return;

  loading.classList.remove("hidden");
  try {
    const resp = await fetch(`data/${name}.json`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    scenarioData = await resp.json();
    currentTime = 0;
    playing = false;
    playBtn.textContent = "\u25B6 Play";
    const maxT = scenarioData.frames[scenarioData.frames.length - 1].t;
    timeline.max = Math.ceil(maxT);
    timeline.value = 0;

    populateGraphDropdowns();
    for (const g of graphs) g.view = null; // reset zoom on scenario change
    drawAllGraphs();
    updateDisplay();

    // Frequency badge
    const hz = scenarioData.frequency_hz || 0;
    freqBadge.textContent = `${hz} Hz`;
    freqBadge.style.display = "inline";

    // Terminal
    termClear();
    termLog(termPrompt(`<span class="sys">Loaded scenario:</span> <span class="cmd-name">${name}</span>`));
    termLog(termPrompt(`<span class="info">${scenarioData.frames.length} frames | ${formatTime(maxT)} duration | ${hz} Hz sample rate</span>`));
    if (scenarioData.commands.length > 0) {
      termLog(termPrompt(`<span class="info">${scenarioData.commands.length} commands queued</span>`));
    }
    termLog(termPrompt(`<span class="info">Press Play to begin telemetry playback</span>`));
  } catch (e) {
    alert(`Failed to load "${name}": ${e.message}\nRun preprocess.py first.`);
  }
  loading.classList.add("hidden");
});

deleteScenarioBtn.addEventListener("click", () => {
  const name = scenarioSelect.value;
  if (!name) return;
  if (!confirm(`Delete scenario "${name}"?\n\nThis only removes the JSON file — source xlsx files are never deleted.`)) return;

  fetch("http://localhost:8766/delete_scenario", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  })
    .then((resp) => resp.json())
    .then((data) => {
      if (data.ok) {
        // Remove from dropdown
        const opt = scenarioSelect.querySelector(`option[value="${name}"]`);
        if (opt) opt.remove();
        scenarioSelect.value = "";
        deleteScenarioBtn.style.display = "none";
        scenarioData = null;
        currentTime = 0;
        freqBadge.style.display = "none";
        drawAllGraphs();
        termClear();
        termLog(termPrompt(`<span class="sys">Deleted scenario:</span> <span class="cmd-name">${name}</span>`));
      } else {
        termLog(termPrompt(`<span class="info">Delete failed: ${data.error}</span>`));
      }
    })
    .catch(() => {
      termLog(termPrompt(`<span class="info">Server unavailable — cannot delete</span>`));
    });
});

// ─── Controls ──────────────────────────────────────────────────────────────────

playBtn.addEventListener("click", () => {
  if (!scenarioData) return;
  playing = !playing;
  playBtn.textContent = playing ? "\u23F8 Pause" : "\u25B6 Play";
  if (playing) {
    termLog(termPrompt(`<span class="sys">Playback started</span> <span class="info">(${playSpeed}x speed)</span>`));
    // Reset if at end
    const maxT = scenarioData.frames[scenarioData.frames.length - 1].t;
    if (currentTime >= maxT - 0.1) {
      currentTime = 0;
      lastLoggedCmdIdx = -1;
    }
  } else {
    termLog(termPrompt(`<span class="sys">Playback paused</span> <span class="ts">@ ${formatTime(currentTime)}</span>`));
  }
});

speedBtn.addEventListener("click", () => {
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  playSpeed = SPEEDS[speedIdx];
  speedBtn.textContent = `${playSpeed}x`;
});

timeline.addEventListener("input", () => {
  if (!scenarioData) return;
  currentTime = parseFloat(timeline.value);
  lastLoggedCmdIdx = -1; // Reset command logging on scrub
  updateDisplay();
  drawAllGraphs();
});

// ─── Interpolation ─────────────────────────────────────────────────────────────

// Fields that wrap at 360° and need circular interpolation
const ANGULAR_FIELDS = new Set(["magnetic_angle", "solar_angle", "target_attitude"]);

// Circular lerp for 0-360° angles: always takes the shortest arc
function angleLerp(a, b, frac) {
  let diff = b - a;
  if (diff > 180) diff -= 360;
  if (diff < -180) diff += 360;
  let result = a + diff * frac;
  if (result < 0) result += 360;
  if (result >= 360) result -= 360;
  return result;
}

function getFrameAt(t) {
  if (!scenarioData || scenarioData.frames.length === 0) return null;
  const frames = scenarioData.frames;

  if (t <= frames[0].t) return { ...frames[0] };
  if (t >= frames[frames.length - 1].t) return { ...frames[frames.length - 1] };

  let lo = 0, hi = frames.length - 1;
  while (lo < hi - 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid;
  }

  const a = frames[lo], b = frames[hi];
  const frac = (t - a.t) / (b.t - a.t || 1);

  const result = { t };
  for (const key of Object.keys(a)) {
    if (key === "t") continue;
    const va = a[key] ?? 0, vb = b[key] ?? 0;
    result[key] = ANGULAR_FIELDS.has(key)
      ? angleLerp(va, vb, frac)
      : va + (vb - va) * frac;
  }
  return result;
}

function getCommandAt(t) {
  if (!scenarioData || !scenarioData.commands) return null;
  let latest = null;
  for (const cmd of scenarioData.commands) {
    if (cmd.t <= t) latest = cmd;
    else break;
  }
  return latest;
}

// ─── Display Update ────────────────────────────────────────────────────────────

function formatTime(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function updateDisplay() {
  if (!scenarioData) return;
  if (liveMode) {
    const now = new Date();
    const hh = String(now.getHours()).padStart(2, "0");
    const mm = String(now.getMinutes()).padStart(2, "0");
    const ss = String(now.getSeconds()).padStart(2, "0");
    timeDisplay.textContent = `LIVE ${hh}:${mm}:${ss}`;
    return;
  }
  const maxT = scenarioData.frames[scenarioData.frames.length - 1].t;
  timeline.value = currentTime;
  timeDisplay.textContent = `${formatTime(currentTime)} / ${formatTime(maxT)}`;
}

// Log commands to terminal as they occur during playback
function checkCommandLog() {
  if (!scenarioData || !scenarioData.commands) return;
  const cmds = scenarioData.commands;
  for (let i = 0; i < cmds.length; i++) {
    if (i <= lastLoggedCmdIdx) continue;
    if (cmds[i].t <= currentTime) {
      const c = cmds[i];
      sfxCommand();
      termLog(
        `<span class="ts">[${formatTime(c.t)}]</span> ` +
        `<span class="prompt">CMD:</span> ` +
        `<span class="cmd-name">${c.name}</span> ` +
        `<span class="cmd-val">${c.value}</span>`
      );
      lastLoggedCmdIdx = i;
    }
  }
}

// ─── Live Telemetry Mode ────────────────────────────────────────────────────────

function setLiveStatus(state, msg) {
  liveStatus.style.display = "inline";
  liveStatus.textContent = msg;
  liveStatus.className = "badge " + state;
}

function connectLive() {
  if (liveWs) return;
  setLiveStatus("connecting", "Connecting...");

  liveWs = new WebSocket("ws://localhost:8765");

  liveWs.onopen = () => {
    liveConnected = true;
    setLiveStatus("connected", "LIVE");
    termLog(termPrompt(`<span class="sys">Live telemetry mode activated</span>`));
  };

  liveWs.onmessage = (event) => {
    const msg = JSON.parse(event.data);

    if (msg.type === "signals") {
      liveSignals = msg.signals;
      // Set up scenarioData to point to liveFrames so existing graph/interpolation code works
      scenarioData = {
        scenario: "live",
        frequency_hz: liveHz,
        signals: liveSignals,
        frames: liveFrames,
        commands: [],
      };
      populateGraphDropdowns();
      for (const g of graphs) g.view = null;
      freqBadge.textContent = "LIVE";
      freqBadge.style.display = "inline";
    }

    if (msg.type === "frame") {
      // Tag live frame with manual_anomaly (preserve ML anomaly_level as-is)
      if (isRecording && manualAnomalyActive) {
        msg.data.manual_anomaly = true;
      }

      liveFrames.push(msg.data);

      // Buffer frame for recording (with time rebased to 0)
      if (isRecording) {
        const recFrame = { ...msg.data, t: msg.data.t - recordingStartTime };
        if (manualAnomalyActive) recFrame.manual_anomaly = true;
        recordedFrames.push(recFrame);
        // Accumulate SHAP regions for recording
        if (recFrame.anomaly_level === "HIGH" && recFrame.shap_top?.length > 0) {
          if (!recordingShapAccumulator) {
            recordingShapAccumulator = { start_t: recFrame.t, features: new Map() };
          }
          for (const feat of recFrame.shap_top) {
            const existing = recordingShapAccumulator.features.get(feat.name) || { sum: 0, count: 0 };
            existing.sum += feat.value;
            existing.count += 1;
            recordingShapAccumulator.features.set(feat.name, existing);
          }
        } else if (recordingShapAccumulator) {
          const topFeatures = [...recordingShapAccumulator.features.entries()]
            .map(([name, { sum, count }]) => ({ name, value: sum / count }))
            .sort((a, b) => b.value - a.value)
            .slice(0, 5);
          recordedShapRegions.push({
            start_t: recordingShapAccumulator.start_t,
            end_t: recFrame.t,
            top_features: topFeatures,
          });
          recordingShapAccumulator = null;
        }
      }

      // Measure actual Hz from recent frames
      if (liveFrames.length >= 2) {
        const recent = liveFrames.slice(-Math.min(20, liveFrames.length));
        const dt = recent[recent.length - 1].t - recent[0].t;
        if (dt > 0) {
          liveHz = Math.round((recent.length - 1) / dt);
          if (scenarioData) scenarioData.frequency_hz = liveHz;
          freqBadge.textContent = `${liveHz} Hz LIVE`;
        }
      }

      // Trim to ~5 minutes of data based on actual rate
      const maxFrames = Math.max(300, liveHz * 300);
      if (liveFrames.length > maxFrames) {
        liveFrames.splice(0, liveFrames.length - maxFrames);
      }
      currentTime = msg.data.t;

      // Update signal min/max dynamically from received data
      if (scenarioData && scenarioData.signals) {
        for (const key of Object.keys(msg.data)) {
          if (key === "t") continue;
          const val = msg.data[key];
          const sig = scenarioData.signals[key];
          if (sig) {
            if (val < sig.min) sig.min = val;
            if (val > sig.max) sig.max = val;
          }
        }
      }

      // Accumulate live SHAP regions from per-frame shap_top
      const frame = msg.data;
      if (frame.anomaly_level === "HIGH" && frame.shap_top?.length > 0) {
        if (!liveShapAccumulator) {
          liveShapAccumulator = { start_t: frame.t, features: new Map() };
        }
        for (const feat of frame.shap_top) {
          const existing = liveShapAccumulator.features.get(feat.name) || { sum: 0, count: 0 };
          existing.sum += feat.value;
          existing.count += 1;
          liveShapAccumulator.features.set(feat.name, existing);
        }
      } else if (liveShapAccumulator) {
        const topFeatures = [...liveShapAccumulator.features.entries()]
          .map(([name, { sum, count }]) => ({ name, value: sum / count }))
          .sort((a, b) => b.value - a.value)
          .slice(0, 5);
        liveShapRegions.push({
          start_t: liveShapAccumulator.start_t,
          end_t: frame.t,
          top_features: topFeatures,
        });
        liveShapAccumulator = null;
      }
    }

    if (msg.type === "command") {
      const cmd = msg.data;
      if (scenarioData) scenarioData.commands.push(cmd);
      if (isRecording) {
        recordedCommands.push({ ...cmd, t: cmd.t - recordingStartTime });
      }
      sfxCommand();
      termLog(
        `<span class="ts">[${formatTime(cmd.t)}]</span> ` +
        `<span class="prompt">CMD:</span> ` +
        `<span class="cmd-name">${cmd.name}</span> ` +
        `<span class="cmd-val">${cmd.value}</span>`
      );
    }

    if (msg.type === "status") {
      if (msg.cosmos) {
        setLiveStatus("connected", "LIVE");
      } else {
        setLiveStatus("disconnected", "No COSMOS");
        termLog(termPrompt(`<span class="info">${msg.msg}</span>`));
      }
    }

  };

  liveWs.onclose = () => {
    liveWs = null;
    liveConnected = false;
    if (liveMode) {
      setLiveStatus("disconnected", "Reconnecting...");
      termLog(termPrompt(`<span class="info">Connection lost, reconnecting...</span>`));
      setTimeout(connectLive, 3000);
    }
  };

  liveWs.onerror = () => {
    setLiveStatus("disconnected", "Connection error");
  };
}

function disconnectLive() {
  if (liveWs) {
    liveWs.onclose = null;  // prevent auto-reconnect
    liveWs.close();
    liveWs = null;
  }
  liveConnected = false;
  liveFrames = [];
  liveSignals = null;
  liveShapRegions = [];
  liveShapAccumulator = null;
  liveStatus.style.display = "none";
}

// ─── Recording ────────────────────────────────────────────────────────────────

function startRecording() {
  isRecording = true;
  recordedFrames = [];
  recordedCommands = [];
  recordedShapRegions = [];
  recordingShapAccumulator = null;
  manualAnomalyActive = false;
  hadManualAnomaly = false;
  recordingStartTime = liveFrames.length > 0 ? liveFrames[liveFrames.length - 1].t : 0;
  // Tell server to start buffering raw COSMOS data for xlsx export
  if (liveWs && liveWs.readyState === WebSocket.OPEN) {
    liveWs.send(JSON.stringify({ type: "start_recording" }));
  }
  recordBtn.classList.add("recording");
  recordBtn.textContent = "\u23FA REC";
  stopRecordBtn.style.display = "inline-block";
  anomalyMarkBtn.style.display = "inline-block";
  anomalyMarkBtn.classList.remove("active");
  anomalyMarkBtn.textContent = "\u26A0 Anomaly";
  termLog(termPrompt(`<span class="sys">Recording started</span>`));
  termLog(termPrompt(`<span class="info">Click "Anomaly" to mark anomalous periods</span>`));
}

function stopRecording() {
  isRecording = false;
  // Tell server to stop buffering raw COSMOS data
  if (liveWs && liveWs.readyState === WebSocket.OPEN) {
    liveWs.send(JSON.stringify({ type: "stop_recording" }));
  }
  manualAnomalyActive = false;
  recordBtn.classList.remove("recording");
  recordBtn.textContent = "\u23FA Record";
  stopRecordBtn.style.display = "none";
  anomalyMarkBtn.style.display = "none";
  anomalyMarkBtn.classList.remove("active");

  if (recordedFrames.length === 0) {
    termLog(termPrompt(`<span class="info">No frames recorded</span>`));
    return;
  }

  // Close any open SHAP accumulator
  if (recordingShapAccumulator && recordedFrames.length > 0) {
    const lastT = recordedFrames[recordedFrames.length - 1].t;
    const topFeatures = [...recordingShapAccumulator.features.entries()]
      .map(([name, { sum, count }]) => ({ name, value: sum / count }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 5);
    recordedShapRegions.push({
      start_t: recordingShapAccumulator.start_t,
      end_t: lastT,
      top_features: topFeatures,
    });
    recordingShapAccumulator = null;
  }

  // Measure frequency from recorded frames
  const duration = recordedFrames[recordedFrames.length - 1].t - recordedFrames[0].t;
  const measuredHz = duration > 0 ? Math.round((recordedFrames.length - 1) / duration) : 1;

  // Auto-determine category based on whether anomaly was ever marked
  const normalizedCategory = hadManualAnomaly ? "anomalous" : "baseline";

  // Auto-name with timestamp
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const timestamp = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}_${pad(now.getHours())}-${pad(now.getMinutes())}-${pad(now.getSeconds())}`;
  const defaultName = `recording_${timestamp}`;

  const name = prompt("Name this recording:", defaultName);
  if (!name) {
    termLog(termPrompt(`<span class="info">Recording discarded</span>`));
    return;
  }

  // Build JSON matching existing scenario format
  const recording = {
    scenario: name,
    category: normalizedCategory,
    frequency_hz: measuredHz,
    signals: liveSignals ? JSON.parse(JSON.stringify(liveSignals)) : {},
    frames: recordedFrames,
    commands: recordedCommands,
    shap_regions: recordedShapRegions,
  };

  // Save to server via HTTP POST
  termLog(termPrompt(`<span class="sys">Saving recording...</span> <span class="cmd-name">${name}.json</span> <span class="info">(${normalizedCategory})</span>`));
  termLog(termPrompt(`<span class="info">${recordedFrames.length} frames | ${formatTime(duration)} duration | ${measuredHz} Hz | ${recordedCommands.length} cmds</span>`));

  fetch("http://localhost:8766/save_recording", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(recording),
  })
    .then((resp) => resp.json())
    .then((data) => {
      if (data.ok) {
        termLog(termPrompt(`<span class="sys">Saved to data folder:</span> <span class="cmd-name">${data.path}</span>`));
        // Add to dropdown immediately
        const group = normalizedCategory === "anomalous" ? anomalousGroup : baselineGroup;
        if (group && !scenarioSelect.querySelector(`option[value="${name}"]`)) {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
          group.appendChild(opt);
        }
      }
    })
    .catch(() => {
      // Fallback: browser download if server is unreachable
      const blob = new Blob([JSON.stringify(recording)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${name}.json`;
      a.click();
      URL.revokeObjectURL(url);
      termLog(termPrompt(`<span class="info">Server unavailable — downloaded to browser instead</span>`));
    });
}

recordBtn.addEventListener("click", () => {
  if (isRecording) return; // use stop button instead
  startRecording();
});

stopRecordBtn.addEventListener("click", () => {
  if (!isRecording) return;
  stopRecording();
});

anomalyMarkBtn.addEventListener("click", () => {
  if (!isRecording) return;
  manualAnomalyActive = !manualAnomalyActive;
  if (manualAnomalyActive) {
    hadManualAnomaly = true;
    anomalyMarkBtn.classList.add("active");
    anomalyMarkBtn.textContent = "\u26A0 ANOMALY ON";
    termLog(termPrompt(`<span class="cmd-val">Anomaly marking ON</span>`));
  } else {
    anomalyMarkBtn.classList.remove("active");
    anomalyMarkBtn.textContent = "\u26A0 Anomaly";
    termLog(termPrompt(`<span class="info">Anomaly marking OFF</span>`));
  }
});

liveBtn.addEventListener("click", () => {
  liveMode = !liveMode;

  if (liveMode) {
    // Enter live mode
    sfxLiveOn();
    liveBtn.classList.add("active");
    playing = false;
    playBtn.textContent = "\u25B6 Play";
    scenarioSelect.disabled = true;
    playBtn.disabled = true;
    speedBtn.disabled = true;
    timeline.disabled = true;

    termClear();
    termLog(termPrompt(`<span class="sys">Entering live telemetry mode...</span>`));
    termLog(termPrompt(`<span class="info">Connecting to ws://localhost:8765</span>`));

    recordBtn.style.display = "inline-block";

    liveFrames = [];
    connectLive();
  } else {
    // Exit live mode — stop recording if active
    if (isRecording) stopRecording();
    recordBtn.style.display = "none";
    stopRecordBtn.style.display = "none";
    anomalyMarkBtn.style.display = "none";

    sfxLiveOff();
    liveBtn.classList.remove("active");
    disconnectLive();
    scenarioSelect.disabled = false;
    playBtn.disabled = false;
    speedBtn.disabled = false;
    timeline.disabled = false;

    // Restore to no scenario selected state
    scenarioData = null;
    currentTime = 0;
    scenarioSelect.value = "";
    freqBadge.style.display = "none";
    updateAnomalyStatus(null);
    drawAllGraphs();

    termClear();
    termLog(termPrompt(`<span class="sys">Live mode disconnected</span>`));
    termLog(termPrompt(`<span class="info">Select a scenario to begin playback</span>`));
  }
});

// ─── Animation Loop ────────────────────────────────────────────────────────────

const clock = new THREE.Clock();
let graphRedrawTimer = 0;

function animate() {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();
  controls.update();

  if (liveMode && liveFrames.length > 0) {
    // In live mode, always use latest frame time
    currentTime = liveFrames[liveFrames.length - 1].t;
    updateDisplay();
    graphRedrawTimer += dt;
    if (graphRedrawTimer > 0.1) {
      graphRedrawTimer = 0;
      for (const g of graphs) g.view = null; // auto-scroll in live mode
      drawAllGraphs();
    }
  } else if (playing && scenarioData) {
    const maxT = scenarioData.frames[scenarioData.frames.length - 1].t;
    currentTime += dt * playSpeed;
    if (currentTime >= maxT) {
      currentTime = maxT;
      playing = false;
      playBtn.textContent = "\u25B6 Play";
      termLog(termPrompt(`<span class="sys">Playback complete</span>`));
    }
    checkCommandLog();
    updateDisplay();

    // Redraw graphs ~10 fps to avoid perf hit
    graphRedrawTimer += dt;
    if (graphRedrawTimer > 0.1) {
      graphRedrawTimer = 0;
      drawAllGraphs();
    }
  }

  // Apply telemetry to 3D model
  if (scenarioData) {
    const frame = getFrameAt(currentTime);
    if (frame) {
      // Reaction wheel spin
      const wheelRadPerSec = ((frame.wheel_speed || 0) * 2 * Math.PI) / 60;
      wheelGroup.rotation.y += wheelRadPerSec * dt;

      // Body yaw from integrated gyroscope data (unwrapped, no 360 artifacts)
      const targetYaw = THREE.MathUtils.degToRad(frame.integrated_yaw ?? frame.magnetic_angle ?? 0);
      // Smooth toward target (handles both scrubbing and playback)
      let diff = targetYaw - esatGroup.rotation.y;
      esatGroup.rotation.y += diff * Math.min(1, dt * 8);

      // Update anomaly status in header
      updateAnomalyStatus(frame);

      // LEDs — red LED lights up during anomaly, green during nominal
      const anomalyLevel = frame.anomaly_level || "NOMINAL";
      const isAnomaly = anomalyLevel === "WARNING" || anomalyLevel === "HIGH";
      ledGreenMat.emissiveIntensity = isAnomaly
        ? 0.05
        : 0.4 + Math.sin(Date.now() * 0.003) * 0.15;
      ledYellowMat.emissiveIntensity = Math.abs(frame.wheel_speed || 0) > 10 ? 0.6 : 0.03;
      ledRedMat.emissiveIntensity = isAnomaly
        ? 0.8 + Math.sin(Date.now() * 0.008) * 0.2
        : ((frame.battery_soc || 100) < 20 || Math.abs(frame.wheel_speed || 0) > 8000 ? 0.8 : 0.03);
    }
  }

  renderer.render(scene, camera);
}

// ─── Resize Handling ───────────────────────────────────────────────────────────

function refreshViewport() {
  const w = container.clientWidth;
  const h = container.clientHeight;
  if (w > 0 && h > 0) {
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }
  drawAllGraphs();
}

window.addEventListener("resize", refreshViewport);

// ResizeObserver to catch layout changes from drag handles
const ro = new ResizeObserver(() => refreshViewport());
ro.observe(container);
ro.observe(document.querySelector(".graph-canvas-wrap"));

// ─── Draggable Vertical Resize (3D <-> Graphs) ────────────────────────────────

const vResize = document.getElementById("v-resize");
const graphsPanel = document.getElementById("graphs-panel");
const mainEl = document.getElementById("main");

let vDragging = false;

vResize.addEventListener("mousedown", (e) => {
  e.preventDefault();
  vDragging = true;
  vResize.classList.add("active");
  document.body.classList.add("resizing");
});

document.addEventListener("mousemove", (e) => {
  if (!vDragging) return;
  const mainRect = mainEl.getBoundingClientRect();
  // graphsPanel is on the right, so its width = right edge - mouse X - handle width
  const newWidth = mainRect.right - e.clientX - vResize.offsetWidth / 2;
  const minGraphW = 260;
  const maxGraphW = mainRect.width - 360; // ensure 3D gets at least 360px
  const clamped = Math.max(minGraphW, Math.min(maxGraphW, newWidth));
  graphsPanel.style.width = clamped + "px";
  refreshViewport();
});

document.addEventListener("mouseup", () => {
  if (vDragging) {
    vDragging = false;
    vResize.classList.remove("active");
    document.body.classList.remove("resizing");
    refreshViewport();
  }
});

// ─── Draggable Horizontal Resize (Controls <-> Terminal) ───────────────────────

const hResize = document.getElementById("h-resize");
const bottomEl = document.getElementById("bottom");

let hDragging = false;

hResize.addEventListener("mousedown", (e) => {
  e.preventDefault();
  hDragging = true;
  hResize.classList.add("active");
  document.body.classList.add("resizing", "resizing-v");
});

document.addEventListener("mousemove", (e) => {
  if (!hDragging) return;
  const bottomRect = bottomEl.getBoundingClientRect();
  // Terminal height = bottom of bottomEl - mouseY - handle - controls height
  const newH = bottomRect.bottom - e.clientY - hResize.offsetHeight / 2;
  const minH = 50;
  const maxH = window.innerHeight - 200; // leave room for header + main
  const clamped = Math.max(minH, Math.min(maxH, newH));
  terminalEl.style.height = clamped + "px";
  refreshViewport();
});

document.addEventListener("mouseup", () => {
  if (hDragging) {
    hDragging = false;
    hResize.classList.remove("active");
    document.body.classList.remove("resizing", "resizing-v");
    refreshViewport();
  }
});

// ─── Start ─────────────────────────────────────────────────────────────────────

loading.classList.add("hidden");
animate();
