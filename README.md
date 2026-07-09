# SUDOKU and AI
## Main idea
I want to use the [Kaggle dataset](https://www.kaggle.com/datasets/bryanpark/sudoku) to train different types of machine learning Algorithms.
The projects would be to explore : 
- genetic algorithms like simulated annealing
- neural networks
- some sort of greedy approach
- anything else I come up with along the way

## Setup
Download the [Kaggle Sudoku dataset](https://www.kaggle.com/datasets/bryanpark/sudoku) and place `sudoku.csv` in the project root (it's gitignored due to size). `data.py` loads it into `(1000000, 9, 9)` arrays of quizzes and solutions.

## Simulated annealing solver
`simulated_annealing.py` solves a sudoku puzzle by treating it as an optimization problem:

1. **Initial state**: each empty cell is filled in per-box with the missing 1-9 digits (`random_initial_state_by_box`), so every box already has no repeats.
2. **Score**: the number of errors in the grid (`state_check`) — empty cells left over, plus duplicate values in any row, column, or box. A perfect solution scores 0.
3. **Mutation**: pick a random box, then swap two of its mutable (originally-empty) cells (`mutate`). This keeps each box valid while perturbing rows/columns.
4. **Acceptance**: better moves are always accepted; worse moves are accepted with probability `exp(-(new_score - old_score) / temp)` (`accept_move`), which lets the search escape local minima.
5. **Cooling**: `temp` is multiplied by `cooling_rate` each step, so the solver becomes less tolerant of bad moves over time.
6. **Restarts**: if the best score hasn't improved for `restart_every` steps, the search resets to the best state found so far and partially reheats (`temp = max(temp, initial_temp * 0.5)`) to avoid getting stuck.

### Usage
```bash
python simulated_annealing.py --index 0 --steps 100000 --temp 2.0 --cooling 0.99995 --restart 10000
```

### Arguments
| Argument | Default | Description |
|---|---|---|
| `--index` | `0` | Which puzzle to solve from the loaded dataset (row index into `puzzles`/`solutions`). |
| `--steps` | `100000` | Maximum number of annealing iterations to run before giving up. |
| `--temp` | `2.0` | Starting temperature — higher means more willingness to accept worse moves early on. |
| `--cooling` | `0.99995` | Multiplier applied to the temperature each step (closer to 1 = slower cooling, more exploration). |
| `--restart` | `10000` | Number of steps without improvement before resetting to the best-known state and reheating. |

The script prints progress every 1000 steps (`iteration`, `temp`, `best score`, `current score`), then prints the final grid, whether it matches the known solution, and the final error score.

