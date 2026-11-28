# Architecture

The scorer is a prompt-conditioned utility network. For a prompt `q` and candidate model `m`, the prompt is encoded as `h(q)` by a frozen encoder and projected to 128 dimensions, the model has a learned embedding `e(m)`, and a utility MLP computes `u(q,m) = g([h(q), e(m)])`. The prompt and model vectors are concatenated and scored by one MLP. This is not a dot-product two-tower model.

The pairwise logit is `u(q,A) - u(q,B)`, and `sigmoid(logit)` estimates the probability that A wins. Swapping A and B changes only the sign of the logit, by construction.

This is a prompt-conditioned Bradley-Terry model (Bradley and Terry, 1952): each candidate has a latent utility for each prompt, and `P(A beats B | q) = sigmoid(u(q,A) - u(q,B))`. Bradley-Terry is the standard model for pairwise preference data and is the same family used for reward models trained from pairwise human or judge labels.

The encoder uses Hugging Face `AutoTokenizer`/`AutoModel` with masked mean pooling and optional L2 normalization. It is frozen. An optional `encoder.revision` pins the exact weights; the checkpoint records it, so serving loads the same encoder as training. The trainable scorer is PyTorch. Candidate IDs are mapped to stable integer indices in the checkpoint; never reorder or mutate that mapping when loading a checkpoint.

The serving API ranks candidates by utility, optionally adjusted by catalog cost (`cost_weight`) and filtered by a cost ceiling (`max_cost_per_1k_tokens`). It does not execute candidates. A production integrator must add provider-specific execution, auth, timeouts, retries, rate limits, token accounting, data retention policy and safe fallback behavior.
