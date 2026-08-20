export const project = {
  university: "MEHRAN UNIVERSITY OF ENGINEERING AND TECHNOLOGY, JAMSHORO",
  department: "Department of Computer Systems Engineering",
  seminar: "Final Year Project - Initial Seminar",
  group: "Group 04",
  title:
    "Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring",
  students: [
    "Habib Rehman | 23CS016 | Group Leader",
    "Shardha Bai | 23CS090",
    "Hassan Ahmed | 23-22CS116",
  ],
  supervisor: "Engr. Rizwan Badar Baloch",
};

export const outline = [
  "Problem and motivation",
  "Relevant work and research gap",
  "Aim, objectives and methodology",
  "Datasets and evaluation",
  "System architecture and scope",
  "Timeline and expected deliverables",
];

export const literature = [
  {
    ref: "[1]",
    work: "MIMII DUE\nTanabe et al., 2021",
    contribution:
      "Industrial machine sounds recorded under source and target operational/environmental conditions; includes pumps.",
    relevance:
      "Primary domain-shift benchmark. Argus will focus first on its pump subset.",
  },
  {
    ref: "[2]",
    work: "MIMII DG\nDohi et al., 2022",
    contribution:
      "Benchmark designed for domain-generalised anomalous sound detection across several industrial machine types.",
    relevance:
      "Secondary cross-machine/generalisation check after the pump study is stable.",
  },
  {
    ref: "[3]",
    work: "DCASE 2021 Task 2\nKawaguchi et al., 2021",
    contribution:
      "Formalised normal-only anomalous sound detection under domain shift with AUC and low-FPR pAUC evaluation.",
    relevance:
      "Supports the evaluation framing, baseline discipline and source/target reporting.",
  },
];

export const objectives = [
  "Build a reproducible, leakage-safe machine-audio pipeline.",
  "Implement waveform and log-mel preprocessing.",
  "Establish classical and deep anomaly-detection baselines.",
  "Develop a compact learned representation and anomaly score.",
  "Evaluate noise augmentation and domain-generalisation strategies.",
  "Report source and target performance separately.",
  "Quantise the selected model and benchmark edge efficiency.",
  "Integrate microphone capture, FastAPI, database and dashboard.",
];

export const datasets = [
  {
    tier: "PRIMARY",
    name: "MIMII DUE - pump subset",
    role: "Source-to-target pump benchmark",
    guardrail: "Train with only data permitted by the frozen normal-only protocol.",
  },
  {
    tier: "SECONDARY",
    name: "MIMII DG",
    role: "Later domain-generalisation and cross-machine validation",
    guardrail: "Begin only after the primary pump experiment matrix is stable.",
  },
  {
    tier: "BACKUP",
    name: "Original MIMII / relevant DCASE development data",
    role: "Additional validation only when technically and licence-wise justified",
    guardrail: "Never expand the dataset to rescue an unfrozen primary study.",
  },
  {
    tier: "LOCAL",
    name: "Normal-condition recordings",
    role: "Microphone robustness, deployment and false-alarm analysis",
    guardrail: "No local fault-detection claim without safe labelled fault data.",
  },
];

export const references = [
  "[1] R. Tanabe et al., \"MIMII DUE: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection with Domain Shifts due to Changes in Operational and Environmental Conditions,\" Proc. IEEE WASPAA, 2021, pp. 21-25. Dataset: Zenodo 4740355.",
  "[2] K. Dohi et al., \"MIMII DG: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection for Domain Generalization Task,\" Proc. DCASE 2022 Workshop, 2022, pp. 1-5. Dataset: Zenodo 6529888.",
  "[3] Y. Kawaguchi et al., \"Description and Discussion on DCASE 2021 Challenge Task 2: Unsupervised Anomalous Sound Detection for Machine Condition Monitoring under Domain Shifted Conditions,\" Proc. DCASE 2021 Workshop, 2021, pp. 186-190.",
  "[4] DCASE Challenge, \"Task 2: Unsupervised Anomalous Sound Detection for Machine Condition Monitoring Applying Domain Generalization Techniques,\" official task page, 2022.",
  "[5] Argus Project Charter v1.0, internal FYP technical and evaluation specification, Aug. 2026.",
];

export const notes = [
  "Good morning. We are presenting Argus, our Final Year Project on acoustic anomaly detection for low-cost edge machine monitoring. The key problem is not simply detecting unusual sound in one laboratory recording. We want to study whether the detector remains useful when noise, operating conditions, microphones and recording environments change. This is an initial seminar, so today we will present the research question, proposed experiments, evaluation discipline and implementation plan. We are not presenting completed model results.",
  "The presentation follows one logical path. We will first explain the monitoring problem and why changing acoustic conditions matter. We will then connect that problem to prior MIMII and DCASE work, state our research question and objectives, and show the planned methodology. The second half covers datasets, evaluation, the edge-to-dashboard architecture, project boundaries and the eight-month schedule. The important point is that the research evidence comes before deployment polish.",
  "Argus listens to a machine rather than claiming to understand every mechanical component. Machines produce repeated acoustic patterns during normal operation. We will learn a representation of permitted normal recordings and calculate an anomaly score for new audio. A high score means the sound differs from learned normal behaviour and inspection is recommended. It does not tell us the exact fault, remaining useful life or failure date. That boundary is essential because the benchmark does not provide labels for every mechanical cause.",
  "Acoustic monitoring is attractive because microphones and low-cost computers can be easier to deploy than specialised instrumentation in some settings. But the microphone captures the full environment, not only the machine. In a controlled recording, interference may be low. In a real workshop, the same machine may be mixed with people, fans, traffic, different microphone responses and changing load. Therefore, low cost alone is not enough. The detector must be evaluated for robustness to normal environmental variation.",
  "The core risk is shortcut learning. A model can learn the recording environment or a specific operating condition instead of stable machine behaviour. When the domain changes, normal target audio may look anomalous, producing false alarms, while true anomalies may be missed. Our challenge is to train without target anomaly examples and still preserve useful target-domain discrimination. We will therefore separate source and target metrics and will not hide domain degradation inside one overall score.",
  "Three authoritative sources shape the project. MIMII DUE provides industrial sounds under source and target operational or environmental conditions and includes pumps, making it our primary benchmark. MIMII DG is designed for domain-generalisation research across other machine types and is a later secondary check, not a pump replacement. DCASE 2021 Task 2 formalises normal-only anomalous sound detection under domain shift and motivates AUC, low-FPR pAUC and disciplined baselines. These works establish the problem; Argus will test a bounded combination of robustness, generalisation and edge efficiency.",
  "The research gap we will address is practical rather than an unsupported novelty claim. Domain shift can reduce anomaly-detection usefulness, while an edge deployment adds model-size and latency constraints. Argus therefore asks whether noise augmentation, normal-only domain-generalised representation learning and compression can retain useful source-to-target performance on low-cost hardware. This question can fail: if the compact robust model does not outperform simpler baselines or quantisation damages detection, we will report that honestly.",
  "The aim is converted into eight measurable objectives. The first three establish validity: governed data, deterministic audio processing and baselines. The next three form the research study: compact representations, noise and domain-generalisation comparisons, and separate source-target evaluation. The last two test engineering feasibility through quantisation, edge measurement and system integration. This order prevents the dashboard from being mistaken for the contribution and prevents deep learning before the evaluation pipeline is trustworthy.",
  "The methodology begins with public datasets, an immutable manifest, recording-level split rules and leakage tests. Audio will then be loaded deterministically, validated, windowed and converted to log-mel or handcrafted features. We will compare a sanity score, One-Class SVM, covariance or Mahalanobis scoring, an autoencoder, pretrained embeddings and a compact learned model. Controlled experiments will change noise augmentation or domain-generalised components while holding splits, preprocessing and seeds fixed. Only a frozen candidate will be compressed and deployed.",
  "Each dataset has one declared role. MIMII DUE pump is the primary source-to-target benchmark. MIMII DG is a later cross-machine or generalisation check after the main pump study is stable. Original MIMII or other DCASE development data are backups, not automatic additions. Local recordings will contain normal operating conditions for microphone robustness and false-alarm measurement; they will not support a fault-diagnosis claim. The final test data remain sealed from preprocessing choices, model selection and threshold calibration.",
  "The evaluation has four evidence groups. Detection uses ROC-AUC, pAUC and thresholded precision, recall and F1. Operational robustness examines false alarms per hour at a calibration-derived threshold. Domain generalisation reports source AUC, target AUC and the source-to-target loss separately. Edge efficiency measures model size, latency, RAM and CPU on the named hardware. Accuracy is not the headline metric because class imbalance can make it misleading. Final-test information will not be used for tuning.",
  "After the research model is frozen, the edge path will capture microphone audio, buffer it, apply the same preprocessing and compute an anomaly score with a compressed model. The edge device makes a local normal or unusual decision and stores events temporarily if the backend is unavailable. FastAPI receives versioned events, a database preserves them and a minimal dashboard displays status, score history and anomaly events. The software demonstrates the model, but it does not replace the controlled research comparisons.",
  "The scope is intentionally narrow. We will study acoustic anomaly detection, source-target robustness, compact modelling, quantisation and an end-to-end prototype. We will not claim exact fault diagnosis, remaining useful life, guaranteed failure prevention, replacement of engineers or industrial safety certification. The expected output is a reproducible research pipeline plus a working edge prototype whose message is simply that the machine sound is unusual and inspection is recommended. The project aligns primarily with SDG 9 and satisfies CEP characteristics through uncertain domains, multidisciplinary integration and constrained resources.",
  "The schedule preserves dependencies. Foundations and leakage control come first, followed by baselines. The compact model is introduced only after those pass. Noise and domain-generalisation experiments occupy the central research period, followed by transfer checks and error analysis. ONNX and INT8 work begin after model freeze, then FastAPI, dashboard and local normal-condition testing. March is reserved for clean reruns, thesis figures, defence and archival. Optional features will be removed before a validity or thesis milestone is delayed.",
  "The literature and dataset references shown here are the authoritative sources used in this seminar. Our closing principle is simple: Argus will be judged by the validity and traceability of its evidence, not by how polished the dashboard looks. We welcome questions about the research design, dataset roles, edge feasibility or project scope.",
];
