/**
 * Estimates required materials, equipment, crew/time, and traffic safety gear
 * for repairing a reported road hazard.
 */
export function getRepairResources(hazard = {}) {
  const damageType = hazard.damageType || hazard.damage_type || 'Pothole';
  const rawSize =
    hazard.estimatedSizeCm ??
    hazard.ai_metrics?.estimated_size_cm ??
    hazard.ai_verification?.metrics?.estimated_size_cm;
  const estimatedSizeCm = Number.isFinite(Number(rawSize)) && Number(rawSize) > 0
    ? Number(rawSize)
    : 45;
  const severity = ['High', 'Medium', 'Low'].includes(hazard.severity)
    ? hazard.severity
    : 'Medium';

  let materials = [];
  let equipment = [];
  let crewAndTime = [];

  if (damageType === 'Pothole') {
    const asphaltQty =
      estimatedSizeCm > 70 || severity === 'High'
        ? '8+ bags (0.25 ton / 200+ kg)'
        : estimatedSizeCm >= 40
          ? '4–6 bags (100–150 kg)'
          : '2 bags (50 kg)';
    const tackCoatQty = estimatedSizeCm > 70 || severity === 'High' ? '4–5 L' : '2–3 L';
    const aggregateQty = estimatedSizeCm > 70 ? '40–60 kg' : '20–30 kg';

    materials = [
      `Cold-mix / Hot-mix bituminous asphalt: ${asphaltQty}`,
      `Bitumen tack coat emulsion: ${tackCoatQty}`,
      `Graded stone aggregate (10–20 mm): ${aggregateQty}`,
    ];
    equipment = [
      'Vibratory plate compactor / mini road roller',
      ...(severity === 'High' ? ['Pavement breaker / jackhammer'] : []),
      'Hand tamper',
      'Stiff road broom & air blower',
    ];
    crewAndTime = [
      severity === 'High' ? '3–4 road maintenance workers' : '2–3 road maintenance workers',
      severity === 'High' || estimatedSizeCm > 70
        ? 'Estimated duration: 90 mins – 2 hours'
        : 'Estimated duration: 45 – 75 mins',
    ];
  } else if (damageType === 'Cracked Road') {
    const sealantQty =
      estimatedSizeCm >= 100 || severity === 'High'
        ? '12–15 kg'
        : estimatedSizeCm >= 60
          ? '8–10 kg'
          : '5–7 kg';

    materials = [
      `Rubberized hot-pour crack sealant: ${sealantQty}`,
      'Dry sand / grit blotter for surface finish',
      ...(severity === 'High' || estimatedSizeCm >= 75
        ? ['Bitumen primer emulsion (for deep structural cracks)']
        : []),
    ];
    equipment = [
      'Crack routing / wire-brush cleaning tool',
      'Heated crack-sealing melter kettle / pour pot',
      'Compressed air lance',
    ];
    crewAndTime = [
      severity === 'High' ? '3 crew members' : '2 crew members',
      severity === 'High' || estimatedSizeCm >= 75
        ? 'Estimated duration: 60 – 90 mins'
        : 'Estimated duration: 30 – 60 mins',
    ];
  } else if (damageType === 'Faded Lane Markings') {
    const paintQty = estimatedSizeCm >= 90 ? '10–15 kg' : '5–8 kg';
    const beadQty = estimatedSizeCm >= 90 ? '2 kg' : '1 kg';

    materials = [
      `Retro-reflective thermoplastic road marking paint (white/yellow): ${paintQty}`,
      `Reflective glass beads: ${beadQty}`,
      'Surface primer for asphalt adhesion',
    ];
    equipment = [
      'Walk-behind thermoplastic applicator / airless spray striper',
      'Gas pre-heater torch',
      'Chalk line & stencil kit',
    ];
    crewAndTime = [
      '2–3 marking technicians',
      'Estimated duration: 30 – 60 mins',
    ];
  } else {
    // Broken Sign
    const boardSize = severity === 'High' || estimatedSizeCm >= 75 ? '900 mm' : '600 mm';
    const concreteBags = severity === 'High' ? '2 bags' : '1 bag';

    materials = [
      `Retro-reflective aluminum sign board (${boardSize})`,
      'GI tubular post (2.5–3 m)',
      `M20 ready-mix concrete (${concreteBags}) for foundation`,
      'Galvanized nuts, bolts & mounting clamps',
    ];
    equipment = [
      'Post-hole digger / auger',
      'Spanner & torque wrench set',
      'Spirit level & portable drill',
    ];
    crewAndTime = [
      '2 technicians',
      'Estimated duration: 45 – 90 mins',
    ];
  }

  const coneCount = severity === 'High' ? '8 cones' : severity === 'Medium' ? '6 cones' : '4 cones';
  const safetyGear = [
    `Reflective traffic cones: ${coneCount}`,
    severity === 'High'
      ? 'Solar LED warning blinker (mandatory for High severity)'
      : 'Solar LED warning blinker (recommended)',
    'High-visibility reflective safety vests (all crew)',
    '"Men at Work" diversion signboards',
  ];

  return {
    damageType,
    estimatedSizeCm,
    severity,
    materials,
    equipment,
    crewAndTime,
    safetyGear,
  };
}
