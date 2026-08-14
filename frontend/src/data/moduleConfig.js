/**
 * Module configuration — defines all 19 V&V modules.
 * Rendered data-driven: sidebar, cards, and detail views all consume this array.
 *
 * `id` must match the keys in data.json → module_results.
 * `number` is the display number from the spec.
 * `category` groups modules in the sidebar.
 * `description` is shown in the detail panel.
 * `dashboardImages` lists the generated chart PNGs for each module.
 */

export const MODULE_CATEGORIES = [
  'V&V Modules',
  'Risk & Criticality',
  'Checklists',
  'Anomaly Reporting',
  'Metrics',
];

export const MODULES = [
  // --- V&V Modules ---
  {
    id: 'requirement_verification',
    number: 1,
    name: 'Requirements Verification',
    shortName: 'Req Verification',
    category: 'V&V Modules',
    description: 'Verify bidirectional requirements traceability (RTM), ML task alignment, and requirement completeness per DRDO Table 11.',
    dashboardImages: [
      { src: '/outputs/requirements_verification_dashboard.png', label: 'Requirements Verification Dashboard' },
    ],
  },
  {
    id: 'requirement_validation',
    number: 2,
    name: 'Requirements Validation',
    shortName: 'Req Validation',
    category: 'V&V Modules',
    description: 'Validate system behavior through scenario-based functional testing and acceptance criteria per DRDO Table 12.',
    dashboardImages: [
      { src: '/outputs/functional_validation_dashboard.png', label: 'Functional Validation Dashboard' },
    ],
  },
  {
    id: 'data_validation',
    number: 3,
    name: 'Data Validation',
    shortName: 'Data Validation',
    category: 'V&V Modules',
    description: 'Validate dataset quality, bias, diversity, and out-of-distribution (OOD) resilience per DRDO Table 8 & Table 14.',
    dashboardImages: [],
  },
  {
    id: 'training_validation',
    number: 4,
    name: 'Training Validation',
    shortName: 'Training',
    category: 'V&V Modules',
    description: 'Validate training effectiveness, evaluate model performance on real and mixed datasets, detect overfitting, and ensure generalization.',
    dashboardImages: [
      { src: '/outputs/learning_curves.png', label: 'Learning Curves' },
    ],
  },
  {
    id: 'model_validation',
    number: 5,
    name: 'Model Validation',
    shortName: 'Model',
    category: 'V&V Modules',
    description: 'Validate model architecture, generalization, and compliance with weighted scoring per DRDO Table 15 & Table 17.',
    dashboardImages: [],
  },
  {
    id: 'deployment',
    number: 6,
    name: 'Deployment Validation',
    shortName: 'Deployment',
    category: 'V&V Modules',
    description: 'Validate deployment readiness, architecture, operational procedures, and human-machine teaming per DRDO Table 9 (Tasks 57–63).',
    dashboardImages: [
      { src: '/outputs/deployment_monitoring.png', label: 'Deployment Monitoring' },
    ],
  },
  {
    id: 'robustness',
    number: 7,
    name: 'Robustness',
    shortName: 'Robustness',
    category: 'V&V Modules',
    description: 'Assess model resilience under noise, edge cases, distributional shift, and adversarial attack vulnerability.',
    dashboardImages: [],
  },
  {
    id: 'safety',
    number: 8,
    name: 'Safety',
    shortName: 'Safety',
    category: 'V&V Modules',
    description: 'Ensure compliance with safety standards (ISO, IEEE), conduct failure mode and effects analysis (FMEA), and hazard mitigation.',
    dashboardImages: [
      { src: '/outputs/safety_assessment_dashboard.png', label: 'Safety Assessment Dashboard' },
    ],
  },
  {
    id: 'security',
    number: 9,
    name: 'Security',
    shortName: 'Security',
    category: 'V&V Modules',
    description: 'Assess security threats and mitigation using STRIDE/DREAD threat modeling and access control evaluation per DRDO Table 8.',
    dashboardImages: [
      { src: '/outputs/security_assessment_dashboard.png', label: 'Security Assessment Dashboard' },
    ],
  },
  {
    id: 'privacy',
    number: 10,
    name: 'Privacy',
    shortName: 'Privacy',
    category: 'V&V Modules',
    description: 'Assess PII detection, k-anonymity, data minimization, and privacy compliance per DRDO advisory guidelines.',
    dashboardImages: [
      { src: '/outputs/privacy_assessment_dashboard.png', label: 'Privacy Assessment Dashboard' },
    ],
  },

  // --- Risk & Criticality ---
  {
    id: 'risk_assessment',
    number: 11,
    name: 'Risk Assessment Matrix',
    shortName: 'Risk Matrix',
    category: 'Risk & Criticality',
    description: 'Maintain the project risk register, assess likelihood and consequence against mission objectives per DRDO Section 3.1 & Appendix B.',
    dashboardImages: [
      { src: '/outputs/risk_assessment_dashboard.png', label: 'Risk Assessment Dashboard' },
      { src: '/outputs/risk_matrix_heatmap.png', label: 'Risk Matrix Heatmap' },
    ],
  },
  {
    id: 'criticality_assessment',
    number: 12,
    name: 'Criticality Level Assessment',
    shortName: 'Criticality',
    category: 'Risk & Criticality',
    description: 'Classify software criticality level (CL1–CL5) based on failure consequences per DRDO Table 1.',
    dashboardImages: [
      { src: '/outputs/criticality_dashboard_Demo_AI_System.png', label: 'Criticality Dashboard' },
    ],
  },
  {
    id: 'module_criticality',
    number: 13,
    name: 'AI Module Criticality',
    shortName: 'Module Crit.',
    category: 'Risk & Criticality',
    description: 'Determine AI module criticality (AICL_H, AICL_M, AICL_L) based on decision impact per DRDO Table 2.',
    dashboardImages: [
      { src: '/outputs/ai_module_criticality_dashboard.png', label: 'AI Module Criticality Dashboard' },
    ],
  },
  {
    id: 'human_intervention',
    number: 14,
    name: 'Human Intervention',
    shortName: 'Human Oversight',
    category: 'Risk & Criticality',
    description: 'Determine required human oversight level (HIL, HOL, HOOL) based on system and module criticality per DRDO Section 4.',
    dashboardImages: [
      { src: '/outputs/human_intervention_dashboard_Demo_AI_System.png', label: 'Human Intervention Dashboard' },
    ],
  },
  {
    id: 'vnv_rigor',
    number: 15,
    name: 'V&V Rigor Levels',
    shortName: 'Rigor Levels',
    category: 'Risk & Criticality',
    description: 'Map V&V Rigor Level (AIVV_N, AIVV_E, AIVV_C) from system criticality and AI module criticality per DRDO Table 3.',
    dashboardImages: [
      { src: '/outputs/vnv_rigor_dashboard_Demo_AI_System.png', label: 'V&V Rigor Dashboard' },
    ],
  },

  // --- Checklists ---
  {
    id: 'rigor_checklist',
    number: 16,
    name: 'Rigor Checklists',
    shortName: 'Checklists',
    category: 'Checklists',
    description: 'Generate V&V activity checklists tailored to AIVV_N / AIVV_E / AIVV_C rigor levels per DRDO Table 5.',
    dashboardImages: [
      { src: '/outputs/vnv_checklist_effort_Demo_AI_System.png', label: 'Checklist Effort Dashboard' },
    ],
  },

  // --- Anomaly Reporting ---
  // The backend merges anomaly reporting into other modules.

  // --- Metrics ---
  {
    id: 'metrics',
    number: 19,
    name: 'Metrics Generation',
    shortName: 'Metrics',
    category: 'Metrics',
    description: 'Calculate comprehensive V&V metrics including anomaly density, test coverage, defect severity, and quality indicators per DRDO guidelines.',
    dashboardImages: [
      { src: '/outputs/metrics_dashboard.png', label: 'Metrics Dashboard' },
    ],
  },
];

/**
 * Derive the status string used for CSS classes from a module result object.
 */
export function getModuleStatus(result) {
  if (!result) return 'idle';
  if (result.readiness === 'ERROR') return 'error';
  if (!result.passed && result.score < 50) return 'fail';
  if (!result.passed) return 'warning';
  if (result.readiness === 'NEEDS_IMPROVEMENT') return 'warning';
  return 'pass';
}

/**
 * Map the six final-outcome categories to the modules that inform them.
 */
export const OUTCOME_MAP = {
  Bias:       ['data_validation', 'training_validation'],
  Safety:     ['safety'],
  Security:   ['security'],
  Robustness: ['robustness'],
  Fairness:   ['data_validation', 'privacy'],
  Reliability:['deployment', 'model_validation'],
};
