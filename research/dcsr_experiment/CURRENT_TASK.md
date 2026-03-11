# CURRENT_TASK

- task_id: dcsr-poc-001
- system_type: paper_reprod
- summary: PoC implementation of DCSR regularization based on PNAS 2025 cortical critical power law paper
- goal: Implement and validate Dynamic Critical Spectral Regularization (DCSR) as a PyTorch module, demonstrating its effect on CIFAR-100 classification with ViT
- success_criteria:
  - DCSRLoss module passes dry-run test (no NaN, backward pass works)
  - Training script runs for baseline and DCSR conditions
  - Metrics logged: D_batch, D_ema, alpha_c, L_spectral per epoch
  - Eigenvalue spectrum visualization generated
- scenarios:
  - Baseline: CrossEntropy only
  - DCSR: CrossEntropy + gamma * L_spectral (gamma=0.1)
- allowed_paths:
  - research/dcsr_experiment/
- out_of_scope:
  - Multi-GPU training
  - Large-scale LLM integration
  - Full hyperparameter search
