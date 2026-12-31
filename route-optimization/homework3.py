import sys
import math
import random
import time
import os

DIST_MATRIX = []

def compute_distance(c1, c2):
    return math.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2 + (c1[2]-c2[2])**2)

def path_cost(path):
    cost = 0.0
    for i in range(len(path) - 1):
        cost += DIST_MATRIX[path[i]][path[i+1]]
    cost += DIST_MATRIX[path[-1]][path[0]]
    return cost

def two_opt(path):
    best_path = path[:]
    n = len(best_path)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                if j - i == 1:
                    continue
                n1, n2 = best_path[i-1], best_path[i]
                n3, n4 = best_path[j], best_path[(j+1) % n]

                old_dist = DIST_MATRIX[n1][n2] + DIST_MATRIX[n3][n4]
                new_dist = DIST_MATRIX[n1][n3] + DIST_MATRIX[n2][n4]

                if new_dist < old_dist - 1e-6:
                    best_path[i:j+1] = reversed(best_path[i:j+1])
                    improved = True
    return best_path

def greedy_path(start_idx, N):
    unvisited = set(range(N))
    unvisited.remove(start_idx)
    path = [start_idx]
    curr = start_idx
    while unvisited:
        next_city = min(unvisited, key=lambda city: DIST_MATRIX[curr][city])
        path.append(next_city)
        unvisited.remove(next_city)
        curr = next_city
    return path


def CreateInitialPopulation(size, cities):
    initial_population = []
    N = len(cities)

    for i in range(min(size // 2, N)):
        base_path = greedy_path(i, N)
        optimized_path = two_opt(base_path)
        initial_population.append(optimized_path)
        
    while len(initial_population) < size:
        path = list(range(N))
        random.shuffle(path)
        initial_population.append(path)

    return initial_population

def CreateMatingPool(population, RankList):
    matingPool = []
    total_fitness = sum([fit for idx, fit in RankList])
    
    if total_fitness == 0:
        probabilities = [1.0 / len(RankList) for _ in RankList]
    else:
        probabilities = [fit / total_fitness for idx, fit in RankList]
        
    for _ in range(len(population)):
        selected_element = random.choices(RankList, weights=probabilities, k=1)[0]
        selected_idx = selected_element[0]
        matingPool.append(population[selected_idx])

    return matingPool

def Crossover(Parent1, Parent2, Start_Index, End_Index):
    size = len(Parent1)
    child = [-1] * size
    
    child[Start_Index:End_Index+1] = Parent1[Start_Index:End_Index+1]
    p1_set = set(child[Start_Index:End_Index+1])
    p2_idx = 0
    for i in range(size):
        if child[i] == -1:
            while Parent2[p2_idx] in p1_set:
                p2_idx += 1
            child[i] = Parent2[p2_idx]
            p2_idx += 1

    return child

def solve():
    global DIST_MATRIX
    start_time = time.process_time()
    
    try:
        with open("input.txt", 'r') as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return

    if not lines:
        return

    N = int(lines[0].strip())
    cities = []
    for i in range(1, N + 1):
        parts = lines[i].strip().split()
        cities.append((int(parts[0]), int(parts[1]), int(parts[2])))

    if N == 1:
        write_output([0], 0.0, cities)
        return
    elif N == 2:
        cost = compute_distance(cities[0], cities[1]) * 2.0
        write_output([0, 1], cost, cities)
        return

    DIST_MATRIX = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i != j:
                DIST_MATRIX[i][j] = compute_distance(cities[i], cities[j])



    TIME_LIMIT = 56.0 

    POP_SIZE = 100 if N <= 100 else 60
    MUTATION_RATE = 0.15

    population = CreateInitialPopulation(POP_SIZE, cities)

    best_overall_path = None
    best_overall_cost = float('inf')
    
    last_improve_time = time.process_time()

    generation = 0
    while (time.process_time() - start_time) < TIME_LIMIT:
        generation += 1

        RankList = []
        for idx, path in enumerate(population):
            cost = path_cost(path)
            fitness = 10000.0 / (cost + 1e-6)
            RankList.append((idx, fitness))

            if cost < best_overall_cost - 1e-4:
                best_overall_cost = cost
                best_overall_path = path[:]
                last_improve_time = time.process_time()

        if (time.process_time() - last_improve_time) > 15.0:
            break

        RankList.sort(key=lambda x: x[1], reverse=True)

        elite_count = max(2, POP_SIZE // 10)
        new_population = []
        for i in range(elite_count):
            elite_idx = RankList[i][0]
            new_population.append(population[elite_idx])

        mating_pool = CreateMatingPool(population, RankList)

        while len(new_population) < POP_SIZE:
            parent1 = random.choice(mating_pool)
            parent2 = random.choice(mating_pool)

            start_idx, end_idx = sorted(random.sample(range(N), 2))
            child = Crossover(parent1, parent2, start_idx, end_idx)

            if random.random() < MUTATION_RATE:
                mut_start, mut_end = sorted(random.sample(range(N), 2))
                child[mut_start:mut_end+1] = reversed(child[mut_start:mut_end+1])

            if random.random() < 0.1:
                child = two_opt(child)

            new_population.append(child)

        population = new_population

    best_overall_path = two_opt(best_overall_path)
    best_overall_cost = path_cost(best_overall_path)

    write_output(best_overall_path, best_overall_cost, cities)

def write_output(best_path, best_cost, cities):
    with open("output.txt", 'w', newline='\n') as f:
        f.write(f"{round(best_cost, 3)}\n")
        for idx in best_path:
            city = cities[idx]
            f.write(f"{city[0]} {city[1]} {city[2]}\n")
        start_city = cities[best_path[0]]
        f.write(f"{start_city[0]} {start_city[1]} {start_city[2]}\n")

if __name__ == "__main__":
    solve()