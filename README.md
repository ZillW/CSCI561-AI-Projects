# CSCI 561 - Foundations of Artificial Intelligence

This repository collects a 3D traveling salesman solver and three independent agents for 5x5 Little Go. Each directory is self-contained. Run commands from the corresponding directory with Python 3 and the standard library.

## Little Go

| Directory | Approach | Local check |
| --- | --- | --- |
| [opening_rl](opening_rl) | Learned opening book with a search fallback | 6 self-tests passed |
| [little_go_rl](little_go_rl) | Monte Carlo training and learned position values | 5 self-tests passed |
| [tactical-search](tactical-search) | Standalone tactical search with bounded caches | Returned a legal move on an empty board |

Run `python selftest.py` in either training directory. Each includes a baseline for comparison. The value-based agent loads `weights.json` from a selected training checkpoint. The opening agent uses `opening_book.json`.

For a move, run `python my_player3.py`. The first line of `input.txt` gives the player number, followed by five rows of the previous board and five rows of the current board. Each row contains five digits, with 0 for empty, 1 for black and 2 for white. The agent writes a coordinate or PASS to `output.txt`. Keep separate working directories for independent games so saved state stays local to each game.

## [3D route optimization](route-optimization)

The solver evolves a population of tours and applies 2-opt to improve the closed route. In the route directory, save the example below as `input.txt` and run `python homework3.py`.

```text
3
0 0 0
3 0 0
0 4 0
```

The first line is the city count. Each remaining line contains three integer coordinates. For this example, `output.txt` should start with a tour length of 12 and list the route back to the starting city.
