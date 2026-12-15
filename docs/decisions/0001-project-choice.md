---
title: 0001 — Project choice: sepsis early warning with external validation
type: decision
id: 0001
date: 2026-12-14
status: accepted
agent: human
tags: [decision, scope]
---

# 0001 — Project choice: sepsis early warning with external validation

## Context
Tony needs one healthcare/medical ML project to support applications for a summer 2027 lab research position.

## Options considered
1. **Sepsis early warning, external validation (PhysioNet 2019)** — open data, tabular, runs on an M4 MacBook Air, clear research question.
2. **Clinical scribe (ASR + diarization + LLM summarization)** — builds on Tony's prior ASR work; harder to evaluate, longer timeline.
3. **ECG 12-lead vs single-lead** — good question; needs signal processing and 1D CNNs.
4. **Skin lesion classifier with fairness analysis** — research angle, but heavily used dataset and noisy skin-tone labels.
5. **Diabetic retinopathy with cross-dataset testing** — similar question to option 1, more computer vision.

## Decision
Option 1.

## Reasoning
Best fit with Tony's statistics/tabular strengths, open access without credentialing, feasible on available hardware, and a real research question (generalization across hospitals) relevant to deployed clinical models.

## Consequences
Option 2 kept as a possible second project — see [[ideas]].

## Links
[[project-brief]] · [[roadmap]] · [[devlog/2026-12-14]]
