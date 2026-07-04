import numpy as np
import get_sudokus from data
puzzels, solutions = get_sudokus()

def empty_number_count(puzzel):

    mask = np.zeros((9, 9), dtype = np.int32)
    comp = puzzel == mask
    return comp.sum()

def row_repeat(puzzel):
    count = 0
    for row in puzzel:
        filled = row[row != 0]
        count +=  len(filled) - len(np.unique(filled))
    return count


def collum_repeat(puzzel):
    count = 0
    for column in puzzel.T:
        filled = column[column != 0]
        count +=  len(filled) - len(np.unique(filled))
    return count


def box_repeat(puzzel):
    #reshape boxes into rows since order doesn't matter it's jusr about the what repeats
    reshaped = puzzle.reshape(3, 3, 3, 3).swapaxes(1, 2)
    boxes = reshaped.reshape(9, 9)
    
    count = 0

    for box in boxes:
        filled = box[box != 0]
        count += len(filled) - len(np.unique(filled))
    return count



def state_check(puzzel):
    num_errors = empty_number_count(puzzel) + row_repeat(puzzel) + collum_repeat(puzzel) + box_repeat(puzzel)
    
    return num_errors


