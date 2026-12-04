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

const NON_ROAD_KEYWORDS = [
  'bunk bed', 'bed', 'four-poster bed', 'studio couch', 'couch', 'quilt', 'pillow',
  'wardrobe', 'closet', 'bookcase', 'chair', 'folding chair', 'rocking chair',
  'desk', 'table', 'dining table', 'wall', 'window shade', 'curtain', 'shoji',
  'radiator', 'backpack', 'bag', 'laptop', 'notebook computer', 'desktop computer',
  'monitor', 'screen', 'crt screen', 'television', 'keyboard', 'computer keyboard',
  'space bar', 'computer mouse', 'mobile phone', 'cellular telephone',
  'hand-held computer', 'printer', 'remote control', 'person', 'man', 'woman',
  'jersey', 'sweatshirt', 'jean', 'shoe', 'sandal', 'toilet', 'toilet seat',
  'toilet paper', 'washbasin', 'bathtub', 'refrigerator', 'microwave',
  'coffee mug', 'water bottle', 'beer bottle', 'wine bottle', 'soda bottle',
  'pizza', 'hamburger', 'hot dog', 'tabby cat', 'persian cat', 'siamese cat',
  'french bulldog', 'airedale terrier', 'sunglasses', 'wig', 'lipstick', 'mask',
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
  const roiPx = (h - roiStartY) * w;

  let skinPx = 0;
  let greenPx = 0;
  let bluePx = 0;
  let brightWhitePx = 0;
  let whitePaintRoiPx = 0;
  let yellowPaintRoiPx = 0;

  const roiLums = new Uint8Array(roiPx);
  const roiGreyMask = new Uint8Array(roiPx);
  let roiIdx = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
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

      // YCrCb skin chrominance approximation
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      if (cr >= 133 && cr <= 173 && cb >= 77 && cb <= 127 && r > g && r > b && sat >= 35 && sat <= 190) {
        skinPx++;
      }

      if (y >= roiStartY) {
        roiLums[roiIdx] = Math.round(lum);
        if (sat < 75 && lum > 15 && lum < 205 && delta < 45) {
          roiGreyMask[roiIdx] = 1;
        }
        roiIdx++;
        if (lum > 165 && sat < 60 && delta < 40) {
          whitePaintRoiPx++;
        }
        if (r > 130 && g > 110 && b < 110 && (r - b) > 35) {
          yellowPaintRoiPx++;
        }
      }
    }
  }

  // Median luminance in ROI
  const sortedLums = Uint8Array.from(roiLums).sort();
  const roadMedian = sortedLums[Math.floor(sortedLums.length * 0.5)] || 100;

  let asphaltRoiPx = 0;
  let smoothGreyRoiPx = 0;
  let darkCavityPx = 0;
  let edgePx = 0;
  const roiH = h - roiStartY;
  for (let y = 1; y < roiH - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (roiLums[p] < roadMedian - 26) darkCavityPx++;
      const gx = Math.abs(roiLums[p + 1] - roiLums[p - 1]);
      const gy = Math.abs(roiLums[p + w] - roiLums[p - w]);
      const localGrad = gx + gy;
      if (localGrad > 45) edgePx++;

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

  return {
    skinRatio: skinPx / totalPx,
    greenRatio: greenPx / totalPx,
    blueRatio: bluePx / totalPx,
    brightWhiteRatio: brightWhitePx / totalPx,
    asphaltRatio: asphaltRoiPx / Math.max(1, roiPx),
    smoothGreyRatio: smoothGreyRoiPx / Math.max(1, roiPx),
    paintRatio: (whitePaintRoiPx + yellowPaintRoiPx) / Math.max(1, roiPx),
    darkCavityRatio: darkCavityPx / Math.max(1, roiPx),
    crackDensity: edgePx / Math.max(1, roiPx),
  };
}

async function checkMobileNetNonRoad(img) {
  if (!mobilenetSession || imagenetClasses.length === 0) return null;
  const tensor = buildInputTensor224(img, true);
  const inputName = mobilenetSession.inputNames[0];
  const outputs = await mobilenetSession.run({ [inputName]: tensor });
  const logits = outputs[mobilenetSession.outputNames[0]].data;
  const probs = softmax(logits);

  const top5 = Array.from(probs)
    .map((p, idx) => ({ p, label: imagenetClasses[idx] || '' }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 5);

  const top1 = top5[0];
  const top1Lower = top1.label.toLowerCase();
  if (top1.p >= 0.12 && NON_ROAD_KEYWORDS.some((kw) => top1Lower.includes(kw))) {
    return top1.label;
  }

  let sum = 0;
  let firstMatch = null;
  for (const item of top5) {
    const low = item.label.toLowerCase();
    if (NON_ROAD_KEYWORDS.some((kw) => low.includes(kw))) {
      sum += item.p;
      if (!firstMatch) firstMatch = item.label;
    }
  }
  if (sum >= 0.22 && firstMatch) return firstMatch;
  return null;
}

export async function analyzeRoadImageInBrowser(imageFile) {
  await initBrowserAI();
  const img = await loadImageElement(imageFile);
  const px = analyzeCanvasPixels(img);

  // 1. MobileNetV2 non-road / indoor object filter (never overridden by YOLO)
  const nonRoadObj = await checkMobileNetNonRoad(img);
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

  // 2. Geometric & color non-road filters
  if (px.skinRatio >= 0.22 && px.asphaltRatio < 0.35) {
    const reason = 'Photo Rejected: Human subject or selfie detected. Please photograph the road hazard.';
    return { is_road_damage: false, damage_type: 'None', severity: 'None', confidence: 0.94, reason, rejection_reason: reason, analysis_details: reason, metrics: {} };
  }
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

  // Refine Cracked Road vs Faded Lane Markings using Canvas paint contrast & crack density
  if (px.paintRatio >= 0.008 && px.crackDensity < 0.08 && (probsMap['Cracked Road'] || 0) < 0.75) {
    const shift = (probsMap['Cracked Road'] || 0) * 0.60;
    probsMap['Cracked Road'] = (probsMap['Cracked Road'] || 0) - shift;
    probsMap['Faded Lane Markings'] = (probsMap['Faded Lane Markings'] || 0) + shift;
  }

  const normalProb = probsMap['Normal Road'] || 0;
  const damageEntries = Object.entries(probsMap).filter(([k]) => k !== 'Normal Road');
  damageEntries.sort((a, b) => b[1] - a[1]);
  const [bestType, bestProb] = damageEntries[0];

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

  // Strict outdoor context validation for Broken Sign
  if (bestType === 'Broken Sign') {
    const hasOutdoorContext = px.blueRatio >= 0.04 || px.greenRatio >= 0.05 || px.asphaltRatio >= 0.12;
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

  if (px.asphaltRatio < 0.16 && bestType !== 'Broken Sign') {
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

  // 4. Physical Severity & Size estimation
  let severity = 'Medium';
  let estimatedSizeCm = 35.0;

  if (bestType === 'Pothole') {
    estimatedSizeCm = Number(Math.max(15, Math.min(px.darkCavityRatio * 320, 120)).toFixed(1));
    severity = (px.darkCavityRatio >= 0.14 || estimatedSizeCm >= 50) ? 'High' : (px.darkCavityRatio >= 0.05 ? 'Medium' : 'Low');
  } else if (bestType === 'Cracked Road') {
    estimatedSizeCm = Number(Math.max(20, Math.min(px.crackDensity * 650, 200)).toFixed(1));
    severity = (px.crackDensity >= 0.14 || estimatedSizeCm >= 95) ? 'High' : (px.crackDensity >= 0.05 ? 'Medium' : 'Low');
  } else if (bestType === 'Broken Sign') {
    estimatedSizeCm = 75.0;
    severity = bestProb >= 0.80 ? 'High' : 'Medium';
  } else {
    estimatedSizeCm = Number(Math.max(30, (1 - Math.min(px.paintRatio * 10, 0.8)) * 150).toFixed(1));
    severity = px.paintRatio < 0.015 ? 'High' : (px.paintRatio < 0.045 ? 'Medium' : 'Low');
  }

  const confidence = Number(Math.min(Math.max(bestProb, 0.50), 0.99).toFixed(2));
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
