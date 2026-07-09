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
    description: 'Verify alignment of ML activities with system requirements. Reviews documentation for traceability and versioning, ensures AI requirements cover functional and non-functional requirements, and generates test cases based on acceptance criteria.',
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
    description: 'Validate that the AI system performs its intended functions correctly by conducting various scenario tests.',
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
    description: 'Validate the quality and quantity of data used for training and testing. Evaluates data sources for reliability, labeling, cleaning, pre-processing, completeness, and bias.',
    dashboardImages: [],
  },
  {
    id: 'training_validation',
    number: 4,
    name: 'Training Validation',
    shortName: 'Training',
    category: 'V&V Modules',
    description: 'Validate the model\'s training effectiveness. Evaluates model performance on real and mixed datasets, detects overfitting, and ensures generalization to unseen data.',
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
    description: 'Validate the appropriateness of the model choice. Assesses model architecture, hyperparameters, and verifies predictions on unseen data.',
    dashboardImages: [],
  },
  {
    id: 'deployment',
    number: 6,
    name: 'Deployment Validation',
    shortName: 'Deployment',
    category: 'V&V Modules',
    description: 'Test the AI module in its deployment environment. Integrates with software and hardware, and tests the model\'s safe functioning in real-world interactions.',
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
    description: 'Assess model robustness under various conditions including noise robustness, edge case testing, and adversarial attack vulnerability.',
    dashboardImages: [],
  },
  {
    id: 'safety',
    number: 8,
    name: 'Safety',
    shortName: 'Safety',
    category: 'V&V Modules',
    description: 'Ensure compliance with safety standards (ISO, IEEE). Conduct failure mode and effects analysis (FMEA).',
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
    description: 'Assess security threats and mitigation using STRIDE/DREAD threat modeling and access control evaluation.',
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
    description: 'Ensure compliance with data protection regulations. Verify data protection measures and anonymization techniques.',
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
    description: 'Evaluate risks for each task. Creates a risk matrix based on mission objectives and potential consequences.',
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
    description: 'Classify software based on risk levels using CL1–CL5 classifications.',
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
    description: 'Determine the criticality of AI modules. Classify modules as High, Medium, or Low impact.',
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
    description: 'Determine the level of human oversight required. Assign oversight based on risk classifications.',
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
    description: 'Map V&V rigor levels (R1–R5) to criticality. Assign appropriate V&V levels based on risk classifications.',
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
    description: 'Generate checklists based on assigned rigor level. Covers test data, requirements verification/validation, data validation, model verification/validation, training validation, performance validation, safety, and reliability checks.',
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
    description: 'Calculate various metrics during V&V including requirements anomaly density, design anomaly density, test coverage, test adequacy, test effectiveness, and defect severity.',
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
