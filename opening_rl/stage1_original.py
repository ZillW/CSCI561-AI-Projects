import sys
import time
from copy import deepcopy

BOARD_SIZE = 5
KOMI = 2.5     
PASS = "PASS"

BLACK = 1
WHITE = 2
EMPTY = 0

SEARCH_ORDER = [
    (2, 2),                                     
    (1, 2), (2, 1), (2, 3), (3, 2),             
    (1, 1), (1, 3), (3, 1), (3, 3),             
    (0, 2), (2, 0), (4, 2), (2, 4),             
    (0, 1), (1, 0), (0, 3), (3, 0),             
    (4, 1), (1, 4), (4, 3), (3, 4), 
    (0, 0), (0, 4), (4, 0), (4, 4)              
]


def get_opponent(piece_type):
    return 2 if piece_type == 1 else 1

def is_valid_coord(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

def get_neighbors(r, c):
    neighbors = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if is_valid_coord(nr, nc):
            neighbors.append((nr, nc))
    return neighbors

def find_group_and_liberties(board, r, c):
    piece_type = board[r][c]
    if piece_type == EMPTY:
        return [], set()

    group = [(r, c)]
    liberties = set()
    queue = [(r, c)]
    visited = {(r, c)}

    while queue:
        curr_r, curr_c = queue.pop(0)
        for nr, nc in get_neighbors(curr_r, curr_c):
            if board[nr][nc] == EMPTY:
                liberties.add((nr, nc))
            elif board[nr][nc] == piece_type and (nr, nc) not in visited:
                visited.add((nr, nc))
                group.append((nr, nc))
                queue.append((nr, nc))
                
    return group, liberties

def remove_group(board, group):
    for r, c in group:
        board[r][c] = EMPTY

def check_and_remove_dead_stones(board, piece_type):
    dead_stones = []
    visited = set()
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == piece_type and (r, c) not in visited:
                group, liberties = find_group_and_liberties(board, r, c)
                for pos in group:
                    visited.add(pos)
                if not liberties: 
                    dead_stones.extend(group)
                    
    remove_group(board, dead_stones)
    return dead_stones

def is_valid_move(board, previous_board, r, c, piece_type):
    if not is_valid_coord(r, c) or board[r][c] != EMPTY:
        return False

    test_board = deepcopy(board)
    test_board[r][c] = piece_type
    opponent = get_opponent(piece_type)

    check_and_remove_dead_stones(test_board, opponent)
    
    _, liberties = find_group_and_liberties(test_board, r, c)
    if not liberties:
        return False 

    if previous_board and test_board == previous_board:
        return False

    return True

def get_valid_moves(board, previous_board, piece_type):
    valid_moves = []
    for r, c in SEARCH_ORDER:
        if is_valid_move(board, previous_board, r, c, piece_type):
            valid_moves.append((r, c))
    return valid_moves

def apply_move(board, r, c, piece_type):
    new_board = deepcopy(board)
    new_board[r][c] = piece_type
    opponent = get_opponent(piece_type)
    check_and_remove_dead_stones(new_board, opponent)
    return new_board

# --- Heuristic Evaluation Function ---

def evaluate_board(board, piece_type):
    my_stones = 0
    opp_stones = 0
    opponent = get_opponent(piece_type)
    
    my_liberties = 0
    opp_liberties = 0
    
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == piece_type:
                my_stones += 1
                _, libs = find_group_and_liberties(board, r, c)
                my_liberties += len(libs)
            elif board[r][c] == opponent:
                opp_stones += 1
                _, libs = find_group_and_liberties(board, r, c)
                opp_liberties += len(libs)

    my_score = my_stones
    opp_score = opp_stones
    
    if piece_type == WHITE:
        my_score += KOMI
    else:
        opp_score += KOMI

    score_diff = my_score - opp_score
    liberty_diff = (my_liberties - opp_liberties) * 0.1
    
    return score_diff + liberty_diff

# --- Minimax with Alpha-Beta Pruning ---

def minimax(board, prev_board, depth, alpha, beta, maximizing_player, current_turn_piece, my_piece):
    if depth == 0:
        return evaluate_board(board, my_piece), None

    valid_moves = get_valid_moves(board, prev_board, current_turn_piece)
    
    if not valid_moves:
        score = evaluate_board(board, my_piece)
        return score, PASS

    best_move = None
    opponent_piece = get_opponent(current_turn_piece)

    if maximizing_player:
        max_eval = float('-inf')
        for move in valid_moves:
            new_board = apply_move(board, move[0], move[1], current_turn_piece)
            eval_score, _ = minimax(new_board, board, depth - 1, alpha, beta, False, opponent_piece, my_piece)
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break 
        return max_eval, best_move
    else:
        min_eval = float('inf')
        for move in valid_moves:
            new_board = apply_move(board, move[0], move[1], current_turn_piece)
            eval_score, _ = minimax(new_board, board, depth - 1, alpha, beta, True, opponent_piece, my_piece)
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move
            beta = min(beta, eval_score)
            if beta <= alpha:
                break 
        return min_eval, best_move

# --- I/O Operations ---

def read_input():
    with open("input.txt", "r") as f:
        lines = f.readlines()
        piece_type = int(lines[0].strip())
        
        previous_board = []
        for i in range(1, 6):
            row = [int(x) for x in list(lines[i].strip())]
            previous_board.append(row)
            
        current_board = []
        for i in range(6, 11):
            row = [int(x) for x in list(lines[i].strip())]
            current_board.append(row)
            
    return piece_type, previous_board, current_board

def write_output(move):
    with open("output.txt", "w") as f:
        if move == PASS:
            f.write("PASS")
        else:
            f.write(f"{move[0]},{move[1]}")


def get_dynamic_depth(stones_on_board):
    if stones_on_board < 10:
        return 4
    elif stones_on_board < 15:
        return 5
    else:
        return 6

# --- Main Agent Logic ---

def main():
    piece_type, prev_board, curr_board = read_input()
    
    stones_on_board = sum(1 for r in range(5) for c in range(5) if curr_board[r][c] != EMPTY)
    
    if stones_on_board == 0 and piece_type == BLACK:
        write_output((2, 2))
        return
    elif stones_on_board == 1 and piece_type == WHITE:
        if curr_board[2][2] == BLACK:
            write_output((2, 1)) 
        else:
            write_output((2, 2)) 
        return
        
    dynamic_max_depth = get_dynamic_depth(stones_on_board)
        
    _, best_move = minimax(curr_board, prev_board, dynamic_max_depth, float('-inf'), float('inf'), True, piece_type, piece_type)
    
    if best_move is None:
        best_move = PASS
        
    write_output(best_move)

if __name__ == "__main__":
    main()