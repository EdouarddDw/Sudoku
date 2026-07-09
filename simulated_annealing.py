import numpy as np
from data import get_sudokus
import argparse


def empty_number_count(puzzle):

    mask = np.zeros((9, 9), dtype = np.int32)
    comp = puzzle == mask
    return comp.sum()

def row_repeat(puzzle):
    count = 0
    for row in puzzle:
        filled = row[row != 0]
        count +=  len(filled) - len(np.unique(filled))
    return count


def collum_repeat(puzzle):
    count = 0
    for column in puzzle.T:
        filled = column[column != 0]
        count +=  len(filled) - len(np.unique(filled))
    return count


def box_repeat(puzzle):
    #reshape boxes into rows since order doesn't matter it's jusr about the what repeats
    reshaped = puzzle.reshape(3, 3, 3, 3).swapaxes(1, 2)
    boxes = reshaped.reshape(9, 9)
    
    count = 0

    for box in boxes:
        filled = box[box != 0]
        count += len(filled) - len(np.unique(filled))
    return count



def state_check(puzzle):
    num_errors = empty_number_count(puzzle) + row_repeat(puzzle) + collum_repeat(puzzle) + box_repeat(puzzle)
    
    return num_errors

def mutable_mask(puzzle):
    return puzzle == 0

def random_initial_state_by_box(puzzle):
    state = puzzle.copy()

    for box_row in range(0, 9, 3):
        for box_col in range(0, 9, 3):
            box = state[box_row:box_row+3, box_col:box_col+3]

            existing = box[box != 0]
            missing = np.setdiff1d(np.arange(1, 10), existing)

            np.random.shuffle(missing)

            empty_positions = np.where(box == 0)
            box[empty_positions] = missing

    return state

# helper chose a random box
def random_mutable_positions(mask):
    while True:
        br = np.random.choice([0, 3, 6])
        bc = np.random.choice([0, 3, 6])
        
        #possible positions within a cell
        positions = np.argwhere(mask[br:br+3, bc:bc+3])
        
        #as long as you havn't found at least 2 mutbale celles in a box continue searching
        if len(positions) >= 2:
            return positions, br, bc

def mutate(state, mask):
    #randomly chose box -> randomly chose 2 mutable numbers -> swap them
    new_state = state.copy()
    
    # randomly chose box
    positions, br, bc = random_mutable_positions(mask)
    
    # chose 2 random mutable cells in said box    
    i, j = np.random.choice(len(positions), 2, replace=False)

    # covert to grid positioning
    r1, c1 = positions[i] + [br, bc]
    r2, c2 = positions[j] + [br, bc]

    #swap both of them
    new_state[r1, c1], new_state[r2, c2] = (
        new_state[r2, c2],
        new_state[r1, c1],
    )
    return new_state

def accept_move(old_score, new_score, temp):
    if new_score < old_score:
        return True

    prob = np.exp(-(new_score - old_score) / temp)
    return np.random.random() < prob

def anneal(puzzle, max_step=100000, temp=2.0, cooling_rate=0.99995, restart_every=10000):
    mask = mutable_mask(puzzle)
    state = random_initial_state_by_box(puzzle)
    score = state_check(state)
    initial_temp = temp

    best_state = state.copy()
    best_score = score
    last_improvement = 0

    for step in range(max_step):
        if step % 1000 == 0:
            print(f"iteration {step}, temp: {temp:.4f}, best score {best_score}, current score {score}")

        candidate = mutate(state, mask)
        candidate_score = state_check(candidate)
        if accept_move(score, candidate_score, temp):
            state = candidate
            score = candidate_score

        if score < best_score:
            best_state = state.copy()
            best_score = score
            last_improvement = step

        if best_score == 0:
            break

        # restart from best state with partial reheat if stuck
        if step - last_improvement > restart_every:
            state = best_state.copy()
            score = best_score
            temp = max(temp, initial_temp * 0.5)
            last_improvement = step

        temp *= cooling_rate

    return best_state, best_score


def check_answer(best_state, solution):
    return np.array_equal(best_state, solution)


def parse_arg():
    parser = argparse.ArgumentParser(description="sudoku Solver using simulated annealing")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--temp", type=float, default=2.0)
    parser.add_argument("--cooling", type=float, default=0.99995)
    parser.add_argument("--restart", type=int, default=10000)
    parser.add_argument("--index", type=int, default=0)

    return parser.parse_args()

def main():
    args = parse_arg()

    print("LODING puzzleS ...")
    puzzles, solutions = get_sudokus()
    print(len(puzzles), " Loaded")
    puzzle = puzzles[args.index]

    best_state, best_score = anneal(
        puzzle,
        max_step=args.steps,
        temp=args.temp,
        cooling_rate=args.cooling,
        restart_every=args.restart,
    )
    print(best_state)
    print('correct?: ', check_answer(best_state, solutions[args.index]))
    print("Score:", best_score)
if __name__ == "__main__":
    main()

