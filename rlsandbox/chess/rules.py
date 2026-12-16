"""Standard chess move generation (a1=0), FEN, terminal state and draw tracking."""
from dataclasses import dataclass
from collections import Counter
import re

WHITE,BLACK=1,-1
PAWN,KNIGHT,BISHOP,ROOK,QUEEN,KING=range(1,7)
PIECES=" pnbrqk"
KNIGHT_DIR=((1,2),(2,1),(2,-1),(1,-2),(-1,-2),(-2,-1),(-2,1),(-1,2))
DIAG=((1,1),(1,-1),(-1,1),(-1,-1))
ORTH=((1,0),(-1,0),(0,1),(0,-1))
KING_DIR=DIAG+ORTH
START_FEN="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

def square(s):
    if len(s)!=2 or s[0] not in "abcdefgh" or s[1] not in "12345678": raise ValueError("Invalid square")
    return ord(s[0])-97+8*(int(s[1])-1)
def name(s): return chr(97+s%8)+str(s//8+1)
def offset(s,df,dr):
    f,r=s%8+df,s//8+dr
    return r*8+f if 0<=f<8 and 0<=r<8 else -1

@dataclass(frozen=True)
class Move:
    src:int
    dst:int
    promotion:int=0
    def uci(self): return name(self.src)+name(self.dst)+(PIECES[self.promotion] if self.promotion else "")
    @classmethod
    def parse(cls,s):
        if not re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?",s): raise ValueError("Invalid UCI move")
        return cls(square(s[:2]),square(s[2:4]),PIECES.index(s[4]) if len(s)==5 else 0)

@dataclass(frozen=True)
class Position:
    board:tuple[int,...]
    turn:int=WHITE
    castle:str="KQkq"
    ep:int=-1
    halfmove:int=0
    fullmove:int=1
    @classmethod
    def from_fen(cls,fen=START_FEN):
        fields=fen.split()
        if len(fields)!=6: raise ValueError("FEN requires six fields")
        rows=fields[0].split("/")
        if len(rows)!=8: raise ValueError("Expected eight ranks")
        b=[]
        for row in reversed(rows):
            rank=[]
            for c in row:
                if c in "12345678": rank.extend([0]*int(c))
                elif c.lower() in PIECES[1:]: rank.append(PIECES.index(c.lower())*(1 if c.isupper() else -1))
                else: raise ValueError("Invalid piece")
            if len(rank)!=8: raise ValueError("Invalid rank")
            b.extend(rank)
        if b.count(KING)!=1 or b.count(-KING)!=1 or fields[1] not in ("w","b"): raise ValueError("Invalid kings or turn")
        c=fields[2].replace("-","")
        if any(x not in "KQkq" for x in c) or len(set(c))!=len(c): raise ValueError("Invalid castling rights")
        ep=-1 if fields[3]=="-" else square(fields[3])
        if ep!=-1 and ep//8 not in (2,5): raise ValueError("Invalid en passant rank")
        h,f=int(fields[4]),int(fields[5])
        if h<0 or f<1: raise ValueError("Invalid clocks")
        return cls(tuple(b),WHITE if fields[1]=="w" else BLACK,"".join(x for x in "KQkq" if x in c),ep,h,f)
    def fen(self):
        rows=[]
        for r in range(7,-1,-1):
            row=""; empty=0
            for p in self.board[8*r:8*r+8]:
                if not p: empty+=1;continue
                if empty: row+=str(empty);empty=0
                row+=PIECES[abs(p)].upper() if p>0 else PIECES[abs(p)]
            if empty: row+=str(empty)
            rows.append(row)
        return "/".join(rows)+f" {'w' if self.turn==WHITE else 'b'} {self.castle or '-'} {name(self.ep) if self.ep>=0 else '-'} {self.halfmove} {self.fullmove}"
    def attacked(self,s,by):
        b=self.board
        for df in (-1,1):
            x=offset(s,df,-by)
            if x>=0 and b[x]==by*PAWN:return True
        for df,dr in KNIGHT_DIR:
            x=offset(s,df,dr)
            if x>=0 and b[x]==by*KNIGHT:return True
        for df,dr in KING_DIR:
            x=offset(s,df,dr)
            if x>=0 and b[x]==by*KING:return True
        for dirs,piece in ((DIAG,BISHOP),(ORTH,ROOK)):
            for df,dr in dirs:
                x=offset(s,df,dr)
                while x>=0:
                    if b[x]:
                        if b[x] in (by*piece,by*QUEEN):return True
                        break
                    x=offset(x,df,dr)
        return False
    def in_check(self,side=None):
        side=self.turn if side is None else side
        return self.attacked(self.board.index(side*KING),-side)
    def pseudo(self):
        b=self.board; side=self.turn
        for s,p in enumerate(b):
            if side*p<=0:continue
            kind=abs(p)
            if kind==PAWN:
                def pawn_move(dst):
                    if dst//8 in (0,7):
                        for prom in (QUEEN,ROOK,BISHOP,KNIGHT):yield Move(s,dst,prom)
                    else:yield Move(s,dst)
                x=offset(s,0,side)
                if x>=0 and not b[x]:
                    yield from pawn_move(x)
                    if s//8==(1 if side==WHITE else 6):
                        y=offset(x,0,side)
                        if not b[y]:yield Move(s,y)
                for df in (-1,1):
                    x=offset(s,df,side)
                    if x>=0 and ((b[x]*side<0 and abs(b[x])!=KING) or (x==self.ep and not b[x] and b[x-8*side]==-side*PAWN)):
                        yield from pawn_move(x)
                continue
            dirs=KNIGHT_DIR if kind==KNIGHT else KING_DIR if kind in (KING,QUEEN) else DIAG if kind==BISHOP else ORTH
            for df,dr in dirs:
                x=offset(s,df,dr)
                while x>=0:
                    if b[x]*side>0 or abs(b[x])==KING:break
                    yield Move(s,x)
                    if b[x] or kind in (KING,KNIGHT):break
                    x=offset(x,df,dr)
            if kind==KING and s==(4 if side==WHITE else 60) and not self.in_check():
                if ("K" if side==WHITE else "k") in self.castle and b[s+3]==side*ROOK and not b[s+1] and not b[s+2] and not self.attacked(s+1,-side) and not self.attacked(s+2,-side):yield Move(s,s+2)
                if ("Q" if side==WHITE else "q") in self.castle and b[s-4]==side*ROOK and not any(b[s-i] for i in (1,2,3)) and not self.attacked(s-1,-side) and not self.attacked(s-2,-side):yield Move(s,s-2)
    def push(self,m):
        """Fast unchecked transition; call play() for external moves."""
        b=list(self.board);p=b[m.src];captured=b[m.dst]; side=self.turn
        b[m.src]=0;b[m.dst]=side*m.promotion if m.promotion else p
        if abs(p)==PAWN and m.dst==self.ep and not captured and m.src%8!=m.dst%8:
            b[m.dst-8*side]=0;captured=-side*PAWN
        if abs(p)==KING and abs(m.dst-m.src)==2:
            rook_src=m.src+3 if m.dst>m.src else m.src-4
            rook_dst=m.src+1 if m.dst>m.src else m.src-1
            b[rook_dst]=b[rook_src];b[rook_src]=0
        rights=self.castle
        if abs(p)==KING:
            for c in ("KQ" if side==WHITE else "kq"):rights=rights.replace(c,"")
        for s,c in ((0,"Q"),(7,"K"),(56,"q"),(63,"k")):
            if m.src==s or m.dst==s:rights=rights.replace(c,"")
        ep=(m.src+m.dst)//2 if abs(p)==PAWN and abs(m.dst-m.src)==16 else -1
        return Position(tuple(b),-side,rights,ep,0 if abs(p)==PAWN or captured else self.halfmove+1,self.fullmove+(side==BLACK))
    def legal(self):
        return [m for m in self.pseudo() if not self.push(m).in_check(self.turn)]
    def play(self,m):
        if isinstance(m,str):m=Move.parse(m)
        if m not in self.legal():raise ValueError("Illegal move")
        return self.push(m)
    def repetition_key(self):
        # An en passant square changes legal positions only if capture is possible.
        ep=self.ep
        if ep>=0 and not any(abs(self.board[m.src])==PAWN and m.dst==ep and m.src%8!=ep%8 for m in self.legal()):ep=-1
        return self.board,self.turn,self.castle,ep
    def insufficient(self):
        pieces=[(s,abs(p)) for s,p in enumerate(self.board) if p and abs(p)!=KING]
        if not pieces:return True
        if len(pieces)==1 and pieces[0][1] in (KNIGHT,BISHOP):return True
        return all(p==BISHOP for _,p in pieces) and len({(s%8+s//8)%2 for s,_ in pieces})==1
    def outcome(self,legal=None,repetitions=1):
        legal=self.legal() if legal is None else legal
        if not legal:return "black" if self.turn==WHITE and self.in_check() else "white" if self.turn==BLACK and self.in_check() else "draw"
        # Sandbox automatically claims available threefold/50-move draws.
        if self.insufficient() or self.halfmove>=100 or repetitions>=3:return "draw"
        return None
    def render(self):
        return "\n".join(str(r+1)+" "+" ".join(PIECES[p].upper() if p>0 else PIECES[-p] if p<0 else "." for p in self.board[r*8:r*8+8]) for r in range(7,-1,-1))+"\n  a b c d e f g h\n"+("White" if self.turn==WHITE else "Black")+" to move"

class Game:
    def __init__(self,position=None):
        self.position=position or Position.from_fen()
        self.history=Counter([self.position.repetition_key()]);self.moves=[]
    def play(self,m,checked=True):
        if isinstance(m,str):m=Move.parse(m)
        self.position=self.position.play(m) if checked else self.position.push(m)
        self.history[self.position.repetition_key()]+=1;self.moves.append(m.uci())
    def outcome(self,legal=None):return self.position.outcome(legal,self.history[self.position.repetition_key()])

def perft(p,depth):
    if depth==0:return 1
    return sum(perft(p.push(m),depth-1) for m in p.legal())
