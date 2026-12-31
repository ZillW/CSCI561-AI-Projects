import importlib.util,random,time
import go_rules as go
from search_core import OriginalSearch,children,evaluate
s=importlib.util.spec_from_file_location('uploaded','stage1_original.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
rng=random.Random(566);positions=[]
for game in range(3):
 state=go.initial()
 for ply in range(22):
  choices=children(state.board,state.previous,state.turn)
  if not choices:break
  if ply in (3,7,12,17,21):positions.append(state)
  state=go.advance(state,rng.choice(choices)[0])
start=time.perf_counter();checks=0
for index,state in enumerate(positions):
 b=[list(state.board[r:r+5]) for r in range(0,25,5)]
 prev=[list(state.previous[r:r+5]) for r in range(0,25,5)]
 for p in range(25):
  assert m.is_valid_move(b,prev,p//5,p%5,state.turn)==(go.play_board(state.board,state.previous,p,state.turn) is not None)
  checks+=1
 assert m.evaluate_board(b,state.turn)==evaluate(state.board,state.turn)
 depth=3 if index<6 else 2
 x,move=m.minimax(b,prev,depth,-float('inf'),float('inf'),True,state.turn,state.turn)
 y,point=OriginalSearch(state.turn).minimax(state.board,state.previous,depth,-float('inf'),float('inf'),state.turn)
 assert x==y and (go.PASS if move=='PASS' else move[0]*5+move[1])==point,(index,x,y,move,point)
print('PASS: exact uploaded original; legality checks=',checks,'evaluation/search positions=',len(positions),'seconds',round(time.perf_counter()-start,2))
