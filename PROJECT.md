# Model-based control for exploration

Use a learned dynamics model to plan exploratory actions. The approach borrows lookahead from model predictive control (MPC) and uses predicted state uniqueness to guide exploration.

## Proposed method

1. Learn a uniqueness encoder that maps a state to a scalar uniqueness score.
2. From the current state, use the learned dynamics model and pruned tree search to predict trajectories up to `k` steps ahead. Use the current policy to propose actions and add substantially more noise than during normal action selection.
3. Score the predicted trajectories using the uniqueness scores of their states. Execute the first action of the highest-scoring trajectory.
4. As training progresses, give less weight to uniqueness and shift toward exploitation.

## Environments

- DeepSea
- Noisy DeepSea

## Open design choices

- How to define uniqueness and train the encoder.
- How to add action noise and prune the search tree.
- How to combine state uniqueness scores into a trajectory score.
- How to schedule the shift from exploration to exploitation.
