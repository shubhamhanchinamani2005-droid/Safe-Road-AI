import * as ort from 'onnxruntime-web';

// Serve WASM binaries from /ort/ with single-threaded WASM (no COOP/COEP headers required on Vercel)
ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1;

const YOLO_LABEL_MAP = {
  pothole: 'Pothole',
  cracked_road: 'Cracked Road',
  broken_sign: 'Broken Sign',
  faded_lane_markings: 'Faded Lane Markings',
  normal_road: 'Normal Road',
};

const FOOTWEAR_KEYWORDS = ['shoe', 'sandal', 'running shoe'];

const POTHOLE_CUE_KEYWORDS = ['manhole cover', 'pot', 'crater', 'cliff', 'stone wall', 'gravel'];

const HUMAN_SELFIE_KEYWORDS = [
  'person', 'man', 'woman', 'groom', 'scuba diver', 'jersey', 'sweatshirt',
  'suit', 'wig', 'mask', 'sunglasses', 'lipstick',
];

const NON_ROAD_KEYWORDS = [
  'bunk bed', 'bed', 'four-poster bed', 'studio couch', 'couch', 'quilt', 'pillow',
  'wardrobe', 'closet', 'bookcase', 'chair', 'folding chair', 'rocking chair',
  'desk', 'table', 'dining table', 'wall', 'window shade', 'curtain', 'shoji',
  'radiator', 'backpack', 'bag', 'laptop', 'notebook computer', 'desktop computer',
  'monitor', 'screen', 'crt screen', 'television', 'keyboard', 'computer keyboard',
  'space bar', 'computer mouse', 'mobile phone', 'cellular telephone',
  'hand-held computer', 'printer', 'remote control', 'jean', 'toilet', 'toilet seat',
  'toilet paper', 'washbasin', 'bathtub', 'refrigerator', 'microwave',
  'coffee mug', 'water bottle', 'beer bottle', 'wine bottle', 'soda bottle',
  'pizza', 'hamburger', 'hot dog', 'tabby cat', 'persian cat', 'siamese cat',
  'french bulldog', 'airedale terrier',
];

let yoloSession = null;
let mobilenetSession = null;
let yoloClasses = ['broken_sign', 'cracked_road', 'faded_lane_markings', 'normal_road', 'pothole'];
let imagenetClasses = [];
let initPromise = null;

export async function initBrowserAI() {
  if (yoloSession) {
    return { yoloLoaded: true, mobilenetLoaded: Boolean(mobilenetSession) };
  }
  if (initPromise) return initPromise;

  initPromise = (async () => {
    const [yoloClsRes, imgNetRes] = await Promise.all([
      fetch('/models/road_yolo_classes.json').catch(() => null),
      fetch('/models/imagenet_classes.json').catch(() => null),
    ]);
    if (yoloClsRes && yoloClsRes.ok) {
      yoloClasses = await yoloClsRes.json();
    }
    if (imgNetRes && imgNetRes.ok) {
      imagenetClasses = await imgNetRes.json();
    }

    yoloSession = await ort.InferenceSession.create('/models/road_yolo_cls.onnx', {
      executionProviders: ['wasm'],
    });

    try {
      mobilenetSession = await ort.InferenceSession.create('/models/mobilenetv2.onnx', {
        executionProviders: ['wasm'],
      });
    } catch (err) {
      console.warn('MobileNetV2 WASM load skipped:', err);
      mobilenetSession = null;
    }

    return { yoloLoaded: Boolean(yoloSession), mobilenetLoaded: Boolean(mobilenetSession) };
  })();

  return initPromise;
}

function loadImageElement(fileOrBlob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(fileOrBlob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

function softmax(arr) {
  let maxVal = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > maxVal) maxVal = arr[i];
  }
  const exps = new Float32Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    const e = Math.exp(arr[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < arr.length; i++) {
    exps[i] /= sum || 1;
  }
  return exps;
}

function buildInputTensor224(img, normalizeImageNet = false) {
  const canvas = document.createElement('canvas');
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, 224, 224);
  const { data } = ctx.getImageData(0, 0, 224, 224);

  const area = 224 * 224;
  const floatData = new Float32Array(3 * area);
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];

  for (let i = 0; i < area; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;
    if (normalizeImageNet) {
      floatData[i] = (r - mean[0]) / std[0];
      floatData[area + i] = (g - mean[1]) / std[1];
      floatData[2 * area + i] = (b - mean[2]) / std[2];
    } else {
      floatData[i] = r;
      floatData[area + i] = g;
      floatData[2 * area + i] = b;
    }
  }
  return new ort.Tensor('float32', floatData, [1, 3, 224, 224]);
}

function analyzeCanvasPixels(img) {
  const maxW = 320;
  const scale = Math.min(1, maxW / img.width);
  const w = Math.max(32, Math.round(img.width * scale));
  const h = Math.max(32, Math.round(img.height * scale));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);

  const totalPx = w * h;
  const roiStartY = Math.floor(h * 0.30);
  // Mask out the bottom ~12% strip (feet/sandals/camera watermarks) for defect & stripe morphology
  const roiEndY = Math.max(roiStartY + 8, Math.floor(h * 0.88));
  const roiH = roiEndY - roiStartY;
  const roiPx = roiH * w;

  let earthTonePx = 0;
  let greenPx = 0;
  let bluePx = 0;
  let brightWhitePx = 0;
  let whitePaintRoiPx = 0;
  let yellowPaintRoiPx = 0;

  const fullMarkerMask = new Uint8Array(totalPx);
  const roiLums = new Uint8Array(roiPx);
  const roiGreyMask = new Uint8Array(roiPx);
  const roiPaintMask = new Uint8Array(roiPx);
  let roiIdx = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const pFull = y * w + x;
      const idx = pFull * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];

      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const delta = maxC - minC;
      const sat = maxC > 0 ? (delta / maxC) * 255 : 0;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;

      if (lum > 220) brightWhitePx++;
      if (g > r + 20 && g > b + 20 && lum > 35) greenPx++;
      if (b > r + 35 && b > g + 10 && sat > 70 && lum > 70) bluePx++;

      // Warm brown/red roadside soil & dry golden grass
      if (r > g && r > b && sat >= 25 && sat <= 195 && lum >= 30 && lum <= 200) {
        earthTonePx++;
      }

      // High-contrast man-made roadside marker/signboard colors (white, red, blue, yellow)
      const isMarkerWhite = lum > 200 && sat < 45 && delta < 35;
      const isMarkerRed = r > 150 && g < 90 && b < 90;
      const isMarkerBlue = b > r + 35 && b > g + 10 && sat > 70 && lum > 60;
      const isMarkerYellow = r > 150 && g > 130 && b < 90 && (r - b) > 45;
      if (y < Math.floor(h * 0.85) && (isMarkerWhite || isMarkerRed || isMarkerBlue || isMarkerYellow)) {
        fullMarkerMask[pFull] = 1;
      }

      if (y >= roiStartY && y < roiEndY) {
        roiLums[roiIdx] = Math.round(lum);
        if (sat < 75 && lum > 15 && lum < 205 && delta < 45) {
          roiGreyMask[roiIdx] = 1;
        }
        const isBrightWhite = lum >= 165 && sat < 55 && delta < 38;
        const isYellowLine = lum >= 165 && r > 135 && g > 115 && b < 110 && (r - b) > 35;
        if (isBrightWhite) whitePaintRoiPx++;
        if (isYellowLine) yellowPaintRoiPx++;
        if (isBrightWhite || isYellowLine) roiPaintMask[roiIdx] = 1;
        roiIdx++;
      }
    }
  }

  // Median luminance in ROI
  const sortedLums = Uint8Array.from(roiLums).sort();
  const roadMedian = sortedLums[Math.floor(sortedLums.length * 0.5)] || 100;

  let asphaltRoiPx = 0;
  let smoothGreyRoiPx = 0;
  let darkCavityPx = 0;
  let darkDefectLumSum = 0;
  let edgePx = 0;
  let defectCount = 0;
  let paintStripePx = 0;
  const defectMask = new Uint8Array(roiPx);

  for (let y = 1; y < roiH - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const isDark = roiLums[p] < roadMedian - 24;
      if (isDark) {
        darkCavityPx++;
        darkDefectLumSum += roiLums[p];
      }
      const gx = Math.abs(roiLums[p + 1] - roiLums[p - 1]);
      const gy = Math.abs(roiLums[p + w] - roiLums[p - w]);
      const localGrad = gx + gy;
      if (localGrad > 45) edgePx++;

      if (isDark || localGrad > 55) {
        defectMask[p] = 1;
        defectCount++;
      }

      // Linear painted stripe check: require continuous horizontal or vertical paint alignment
      if (roiPaintMask[p] === 1) {
        const horizRun = roiPaintMask[p - 1] === 1 && roiPaintMask[p + 1] === 1;
        const vertRun = roiPaintMask[p - w] === 1 && roiPaintMask[p + w] === 1;
        if (horizRun || vertRun) {
          paintStripePx++;
        }
      }

      // Require granular stone/aggregate micro-texture before counting grey pixels as road asphalt
      if (roiGreyMask[p] === 1) {
        if (localGrad >= 8) {
          asphaltRoiPx++;
        } else {
          smoothGreyRoiPx++;
        }
      }
    }
  }

  // Connected-component spatial morphology on defectMask
  const visited = new Uint8Array(roiPx);
  const queue = new Int32Array(roiPx);
  let largestArea = 0;
  let largestFillRatio = 0;
  let largestCompactness = 0;
  let largestAspectRatio = 1;
  let largestBboxW = 0;
  let largestBboxH = 0;

  for (let start = 0; start < roiPx; start++) {
    if (defectMask[start] !== 1 || visited[start] === 1) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    visited[start] = 1;

    let area = 0;
    let perimeter = 0;
    let minX = w;
    let maxX = 0;
    let minY = roiH;
    let maxY = 0;

    while (head < tail) {
      const curr = queue[head++];
      area++;
      const cy = Math.floor(curr / w);
      const cx = curr - cy * w;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      const nbs = [
        cx > 0 ? curr - 1 : -1,
        cx < w - 1 ? curr + 1 : -1,
        cy > 0 ? curr - w : -1,
        cy < roiH - 1 ? curr + w : -1,
      ];
      let isBoundary = false;
      for (let i = 0; i < 4; i++) {
        const nb = nbs[i];
        if (nb < 0 || defectMask[nb] !== 1) {
          isBoundary = true;
        } else if (visited[nb] === 0) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
      if (isBoundary) perimeter++;
    }

    if (area >= 12 && area > largestArea) {
      largestArea = area;
      largestBboxW = maxX - minX + 1;
      largestBboxH = maxY - minY + 1;
      largestFillRatio = area / Math.max(1, largestBboxW * largestBboxH);
      largestCompactness = (4 * Math.PI * area) / Math.max(1, perimeter * perimeter);
      largestAspectRatio = Math.max(largestBboxW / Math.max(1, largestBboxH), largestBboxH / Math.max(1, largestBboxW));
    }
  }

  // Connected-component band morphology on roiPaintMask (for Faded Lane Markings)
  const paintVisited = new Uint8Array(roiPx);
  let paintLargestArea = 0;
  let paintAspectRatio = 1;
  let paintBrokenRatio = 0;

  for (let start = 0; start < roiPx; start++) {
    if (roiPaintMask[start] !== 1 || paintVisited[start] === 1) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    paintVisited[start] = 1;

    let pArea = 0;
    let pMinX = w;
    let pMaxX = 0;
    let pMinY = roiH;
    let pMaxY = 0;

    while (head < tail) {
      const curr = queue[head++];
      pArea++;
      const cy = Math.floor(curr / w);
      const cx = curr - cy * w;
      if (cx < pMinX) pMinX = cx;
      if (cx > pMaxX) pMaxX = cx;
      if (cy < pMinY) pMinY = cy;
      if (cy > pMaxY) pMaxY = cy;

      const nbs = [
        cx > 0 ? curr - 1 : -1,
        cx < w - 1 ? curr + 1 : -1,
        cy > 0 ? curr - w : -1,
        cy < roiH - 1 ? curr + w : -1,
      ];
      for (let i = 0; i < 4; i++) {
        const nb = nbs[i];
        if (nb >= 0 && roiPaintMask[nb] === 1 && paintVisited[nb] === 0) {
          paintVisited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }

    if (pArea >= 10 && pArea > paintLargestArea) {
      paintLargestArea = pArea;
      const pW = pMaxX - pMinX + 1;
      const pH = pMaxY - pMinY + 1;
      paintAspectRatio = Math.max(pW / Math.max(1, pH), pH / Math.max(1, pW));
      const pFill = pArea / Math.max(1, pW * pH);
      paintBrokenRatio = Math.max(0, Math.min(1, 1 - pFill));
    }
  }

  // Count vertically aligned marker/post pixels
  let verticalMarkerPx = 0;
  const markerLimitY = Math.floor(h * 0.85);
  for (let y = 1; y < markerLimitY - 1; y++) {
    for (let x = 0; x < w; x++) {
      const pFull = y * w + x;
      if (fullMarkerMask[pFull] === 1 && fullMarkerMask[pFull - w] === 1 && fullMarkerMask[pFull + w] === 1) {
        verticalMarkerPx++;
      }
    }
  }

  const meanDarkLum = darkCavityPx > 0 ? darkDefectLumSum / darkCavityPx : roadMedian;
  const defectContrast = Math.max(0, Math.min(1, (roadMedian - meanDarkLum) / Math.max(40, roadMedian)));

  return {
    roiW: w,
    roiH,
    earthToneRatio: earthTonePx / totalPx,
    verticalMarkerRatio: verticalMarkerPx / totalPx,
    greenRatio: greenPx / totalPx,
    blueRatio: bluePx / totalPx,
    brightWhiteRatio: brightWhitePx / totalPx,
    asphaltRatio: asphaltRoiPx / Math.max(1, roiPx),
    smoothGreyRatio: smoothGreyRoiPx / Math.max(1, roiPx),
    paintRatio: (whitePaintRoiPx + yellowPaintRoiPx) / Math.max(1, roiPx),
    paintStripeRatio: paintStripePx / Math.max(1, roiPx),
    paintAspectRatio,
    paintBrokenRatio,
    darkCavityRatio: darkCavityPx / Math.max(1, roiPx),
    crackDensity: edgePx / Math.max(1, roiPx),
    defectCoverageRatio: defectCount / Math.max(1, roiPx),
    defectContrast,
    largestArea,
    largestFillRatio,
    largestCompactness,
    largestAspectRatio,
    largestBboxW,
    largestBboxH,
  };
}

async function checkMobileNetNonRoad(img, px) {
  if (!mobilenetSession || imagenetClasses.length === 0) {
    return { nonRoadObj: null, humanSelfieObj: null, hasPotholeCue: false };
  }
  const tensor = buildInputTensor224(img, true);
  const inputName = mobilenetSession.inputNames[0];
  const outputs = await mobilenetSession.run({ [inputName]: tensor });
  const logits = outputs[mobilenetSession.outputNames[0]].data;
  const probs = softmax(logits);

  const top5 = Array.from(probs)
    .map((p, idx) => ({ p, label: imagenetClasses[idx] || '' }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 5);

  const hasPotholeCue = top5.some((item) => {
    const low = item.label.toLowerCase();
    return POTHOLE_CUE_KEYWORDS.some((kw) => low.includes(kw));
  });

  const hasOutdoorStructure =
    px.asphaltRatio >= 0.12 || (px.greenRatio + px.earthToneRatio) >= 0.25;

  const isHumanLabel = (low) => HUMAN_SELFIE_KEYWORDS.some((kw) => low.includes(kw));
  const isMatchedNonRoad = (low) => {
    if (NON_ROAD_KEYWORDS.some((kw) => low.includes(kw))) return true;
    // Allow minor shoe/sandal edge when photographing downward at real asphalt (>= 45%)
    if (px.asphaltRatio < 0.45 && FOOTWEAR_KEYWORDS.some((kw) => low.includes(kw))) return true;
    return false;
  };

  const top1 = top5[0];
  const top1Lower = top1.label.toLowerCase();

  // Only reject as human/selfie if MobileNetV2 predicts human/face/clothing AND image lacks outdoor road/roadside structure
  let humanSelfieObj = null;
  if (!hasOutdoorStructure) {
    if (top1.p >= 0.20 && isHumanLabel(top1Lower)) {
      humanSelfieObj = top1.label;
    } else {
      let humanSum = 0;
      let firstHuman = null;
      for (const item of top5) {
        const low = item.label.toLowerCase();
        if (isHumanLabel(low)) {
          humanSum += item.p;
          if (!firstHuman) firstHuman = item.label;
        }
      }
      if (humanSum >= 0.35 && firstHuman) humanSelfieObj = firstHuman;
    }
  }
  if (humanSelfieObj) {
    return { nonRoadObj: null, humanSelfieObj, hasPotholeCue };
  }

  if (top1.p >= 0.12 && isMatchedNonRoad(top1Lower)) {
    return { nonRoadObj: top1.label, humanSelfieObj: null, hasPotholeCue };
  }

  let sum = 0;
  let firstMatch = null;
  for (const item of top5) {
    const low = item.label.toLowerCase();
    if (isMatchedNonRoad(low)) {
      sum += item.p;
      if (!firstMatch) firstMatch = item.label;
    }
  }
  if (sum >= 0.22 && firstMatch) return { nonRoadObj: firstMatch, humanSelfieObj: null, hasPotholeCue };
  return { nonRoadObj: null, humanSelfieObj: null, hasPotholeCue };
}

export async function analyzeRoadImageInBrowser(imageFile) {
  await initBrowserAI();
  const img = await loadImageElement(imageFile);
  const px = analyzeCanvasPixels(img);

  // 1. MobileNetV2 human/selfie & non-road / indoor object filter
  const { nonRoadObj, humanSelfieObj, hasPotholeCue } = await checkMobileNetNonRoad(img, px);
  if (humanSelfieObj) {
    const reason = 'Photo Rejected: Human subject or selfie detected. Please photograph the road hazard.';
    return {
      is_road_damage: false,
      damage_type: 'None',
      severity: 'None',
      confidence: 0.94,
      reason,
      rejection_reason: reason,
      analysis_details: reason,
      metrics: {
        asphalt_ratio: Number(px.asphaltRatio.toFixed(3)),
        detected_class: humanSelfieObj,
      },
    };
  }
  if (nonRoadObj) {
    const reason = `Non-road / indoor scene detected (${nonRoadObj}) — please upload a photo of a damaged road or street sign`;
    return {
      is_road_damage: false,
      damage_type: 'None',
      severity: 'None',
      confidence: 0.95,
      reason,
      rejection_reason: reason,
      analysis_details: reason,
      metrics: { asphalt_ratio: Number(px.asphaltRatio.toFixed(3)) },
    };
  }

  // 2. Smooth indoor wall / ceiling check (grey shadows without granular road texture)
  if (px.smoothGreyRatio > 0.35 && px.asphaltRatio < 0.18) {
    const reason = 'Non-road / indoor scene detected — smooth indoor wall or ceiling lacks road surface texture';
    return {
      is_road_damage: false,
      damage_type: 'None',
      severity: 'None',
      confidence: 0.93,
      reason,
      rejection_reason: reason,
      analysis_details: reason,
      metrics: {
        asphalt_ratio: Number(px.asphaltRatio.toFixed(3)),
        smooth_grey_ratio: Number(px.smoothGreyRatio.toFixed(3)),
      },
    };
  }

  // 3. Geometric & color non-road filters (warm soil/dry grass are NOT rejected as human skin)
  if (px.greenRatio > 0.60) {
    const reason = 'Photo Rejected: Excessive vegetation detected. Please photograph the road surface.';
    return { is_road_damage: false, damage_type: 'None', severity: 'None', confidence: 0.92, reason, rejection_reason: reason, analysis_details: reason, metrics: {} };
  }
  if (px.blueRatio > 0.50 && px.asphaltRatio < 0.15) {
    const reason = 'Photo Rejected: Sky or water detected. Please point the camera toward the road surface.';
    return { is_road_damage: false, damage_type: 'None', severity: 'None', confidence: 0.92, reason, rejection_reason: reason, analysis_details: reason, metrics: {} };
  }
  if (px.brightWhiteRatio > 0.65 && px.crackDensity < 0.05) {
    const reason = 'Photo Rejected: Document or bright blank surface detected. Please upload a photo of the damaged road.';
    return { is_road_damage: false, damage_type: 'None', severity: 'None', confidence: 0.92, reason, rejection_reason: reason, analysis_details: reason, metrics: {} };
  }

  // 3. YOLOv8n-cls ONNX 5-class inference
  const yoloTensor = buildInputTensor224(img, false);
  const inputName = yoloSession.inputNames[0];
  const outputs = await yoloSession.run({ [inputName]: yoloTensor });
  const rawOut = outputs[yoloSession.outputNames[0]].data;

  let minV = Infinity;
  let sumV = 0;
  for (let i = 0; i < rawOut.length; i++) {
    if (rawOut[i] < minV) minV = rawOut[i];
    sumV += rawOut[i];
  }
  const probs = (minV < 0 || Math.abs(sumV - 1.0) > 0.05) ? softmax(rawOut) : rawOut;

  const probsMap = {};
  yoloClasses.forEach((clsKey, idx) => {
    const displayName = YOLO_LABEL_MAP[clsKey] || clsKey;
    probsMap[displayName] = Number(probs[idx] || 0);
  });

  // Refine Faded Lane Markings vs Pothole vs Cracked Road using painted stripe geometry + spatial morphology
  const hasPaintedStripe = px.paintStripeRatio >= 0.012 && px.darkCavityRatio < 0.12;
  if (hasPaintedStripe && px.crackDensity < 0.08 && (probsMap['Cracked Road'] || 0) < 0.75) {
    const shift = (probsMap['Cracked Road'] || 0) * 0.60;
    probsMap['Cracked Road'] = (probsMap['Cracked Road'] || 0) - shift;
    probsMap['Faded Lane Markings'] = (probsMap['Faded Lane Markings'] || 0) + shift;
  }

  const normalProb = probsMap['Normal Road'] || 0;
  const damageEntries = Object.entries(probsMap).filter(([k]) => k !== 'Normal Road');
  damageEntries.sort((a, b) => b[1] - a[1]);
  let [bestType, bestProb] = damageEntries[0];

  if (normalProb > 0.70 || normalProb >= bestProb) {
    const reason = 'Undamaged Road Surface: Road pavement was detected, but no road damage was found.';
    return {
      is_road_damage: false,
      damage_type: 'None',
      severity: 'None',
      confidence: Number(normalProb.toFixed(2)),
      reason,
      rejection_reason: reason,
      analysis_details: reason,
      metrics: { asphalt_ratio: Number(px.asphaltRatio.toFixed(3)) },
    };
  }

  const hasRoadsideContext =
    px.asphaltRatio >= 0.12 && (px.greenRatio + px.earthToneRatio) >= 0.25;
  const hasRoadsideBackground =
    px.blueRatio >= 0.04 || px.greenRatio >= 0.05 || px.earthToneRatio >= 0.15;

  // Strict outdoor context validation for Broken Sign
  if (bestType === 'Broken Sign') {
    const hasOutdoorContext = hasRoadsideContext || hasRoadsideBackground || px.asphaltRatio >= 0.12;
    if (!hasOutdoorContext) {
      const reason = 'Non-road / indoor scene detected — please upload an outdoor photo of a damaged road or street sign';
      return {
        is_road_damage: false,
        damage_type: 'None',
        severity: 'None',
        confidence: 0.91,
        reason,
        rejection_reason: reason,
        analysis_details: reason,
        metrics: { asphalt_ratio: Number(px.asphaltRatio.toFixed(3)) },
      };
    }
  }

  if (px.asphaltRatio < 0.16 && !hasRoadsideContext && bestType !== 'Broken Sign') {
    const reason = 'No Road Surface Detected: The photo does not show a road or pavement surface.';
    return {
      is_road_damage: false,
      damage_type: 'None',
      severity: 'None',
      confidence: 0.90,
      reason,
      rejection_reason: reason,
      analysis_details: reason,
      metrics: { asphalt_ratio: Number(px.asphaltRatio.toFixed(3)) },
    };
  }

  // Morphology helpers for 4-class order
  const isPaintedLaneBand =
    px.asphaltRatio >= 0.60 &&
    px.paintAspectRatio >= 2.5 &&
    px.paintStripeRatio >= 0.010 &&
    px.darkCavityRatio < 0.14;
  const isLinearFracture =
    px.largestAspectRatio >= 2.4 ||
    (px.largestFillRatio < 0.38 && px.crackDensity >= 0.04);
  const isBasinShape =
    (hasPotholeCue && !isLinearFracture) ||
    (px.largestFillRatio >= 0.36 && px.largestAspectRatio < 2.4 && Math.min(px.largestBboxW, px.largestBboxH) >= px.roiW * 0.08) ||
    (px.largestCompactness >= 0.12 && px.darkCavityRatio >= 0.06 && !isLinearFracture);

  let morphologyBonus = 0;

  // Ordered 4-class classification:
  // 1st Check — Broken Sign: side-of-road/upright view (asphaltRatio < 0.55 + roadside background) with vertical pole/sign geometry
  if (px.asphaltRatio < 0.55 && hasRoadsideBackground && px.verticalMarkerRatio >= 0.015) {
    bestType = 'Broken Sign';
    bestProb = Math.max(probsMap['Broken Sign'] || 0, 0.62);
    morphologyBonus = 0.08;
  } else if (isPaintedLaneBand) {
    // 2nd Check — Faded Lane Markings: asphalt >= 0.60 with elongated bright white/yellow band (aspect >= 2.5)
    bestType = 'Faded Lane Markings';
    bestProb = Math.max(probsMap['Faded Lane Markings'] || 0, 0.60);
    morphologyBonus = 0.10;
  } else if (px.asphaltRatio >= 0.60 && isLinearFracture && !isBasinShape) {
    // 3rd Check — Cracked Road: thin, elongated or branching dark fractures
    bestType = 'Cracked Road';
    bestProb = Math.max(probsMap['Cracked Road'] || 0, 0.58);
    morphologyBonus = 0.10;
  } else if (isBasinShape) {
    // 4th Check — Pothole: compact, relatively filled dark depression surrounded by lighter asphalt
    bestType = 'Pothole';
    bestProb = Math.max(probsMap['Pothole'] || 0, 0.58);
    morphologyBonus = 0.10;
  } else if (bestType === 'Faded Lane Markings' && !hasPaintedStripe) {
    // Do NOT leave bare asphalt or dark cracks as Faded Lane Markings without painted stripe geometry
    if (px.darkCavityRatio >= 0.05 && !isLinearFracture) {
      bestType = 'Pothole';
      bestProb = Math.max(probsMap['Pothole'] || 0, 0.56);
    } else {
      bestType = 'Cracked Road';
      bestProb = Math.max(probsMap['Cracked Road'] || 0, 0.56);
    }
  }

  // 4. Physical Severity & Dynamic Size estimation
  let severity = 'Medium';
  let estimatedSizeCm = Number(Math.max(25, Math.min(25 + px.defectCoverageRatio * 480, 150)).toFixed(1));

  if (bestType === 'Pothole') {
    if (px.defectCoverageRatio >= 0.14 || (estimatedSizeCm >= 65 && px.defectContrast >= 0.25)) {
      severity = 'High';
    } else if (estimatedSizeCm >= 40 || px.defectCoverageRatio >= 0.05) {
      severity = 'Medium';
    } else {
      severity = 'Low';
    }
  } else if (bestType === 'Cracked Road') {
    if (estimatedSizeCm >= 85 || (px.defectCoverageRatio >= 0.16 && px.crackDensity >= 0.09)) {
      severity = 'High';
    } else {
      severity = 'Medium';
    }
  } else if (bestType === 'Broken Sign') {
    estimatedSizeCm = 75.0;
    severity = bestProb >= 0.80 ? 'High' : 'Medium';
  } else {
    // Faded Lane Markings: do NOT pass bright paint pixels to pothole sizing
    estimatedSizeCm = Number(Math.max(30, (1 - Math.min(px.paintStripeRatio * 10, 0.8)) * 120).toFixed(1));
    severity = (px.paintBrokenRatio >= 0.45 || px.paintStripeRatio < 0.022) ? 'Medium' : 'Low';
  }

  const confidence = Number(Math.min(Math.max(bestProb + morphologyBonus, 0.55), 0.98).toFixed(2));
  const reason = `Verified Road Damage: ${bestType} (${severity} Severity, ${Math.round(confidence * 100)}% Confidence). On-Device AI.`;

  return {
    is_road_damage: true,
    damage_type: bestType,
    severity,
    confidence,
    reason,
    rejection_reason: '',
    analysis_details: reason,
    metrics: {
      asphalt_ratio: Number(px.asphaltRatio.toFixed(3)),
      asphalt_pct: Number((px.asphaltRatio * 100).toFixed(1)),
      estimated_size_cm: estimatedSizeCm,
      pothole_score: Number((probsMap['Pothole'] || 0).toFixed(2)),
      crack_score: Number((probsMap['Cracked Road'] || 0).toFixed(2)),
      marking_score: Number((probsMap['Faded Lane Markings'] || 0).toFixed(2)),
      sign_score: Number((probsMap['Broken Sign'] || 0).toFixed(2)),
    },
  };
}
