"""
Advanced AI Chess Engine with Deep Learning and Neural Networks
Repository: Chess-Engine
Author: AI Assistant
Description: Comprehensive chess engine with ML-powered position evaluation, move prediction, and game analysis
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import chess
import chess.pgn
import chess.engine
import chess.svg
from collections import defaultdict, deque
import pickle
import json
import logging
import time
import random
import re
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
import threading
from concurrent.futures import ThreadPoolExecutor
import sqlite3
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GamePhase(Enum):
    OPENING = "opening"
    MIDDLEGAME = "middlegame"
    ENDGAME = "endgame"

@dataclass
class MoveEvaluation:
    """Structure for move evaluation results"""
    move: chess.Move
    score: float
    depth: int
    principal_variation: List[chess.Move]
    evaluation_time: float
    nodes_evaluated: int

@dataclass
class PositionAnalysis:
    """Comprehensive position analysis"""
    fen: str
    evaluation: float
    best_move: chess.Move
    game_phase: GamePhase
    material_balance: int
    king_safety: Dict[chess.Color, float]
    pawn_structure: Dict[str, float]
    piece_activity: Dict[str, float]
    tactical_motifs: List[str]

class ChessDataset(Dataset):
    """Dataset for training chess neural networks"""
    
    def __init__(self, positions: List[str], evaluations: List[float], moves: List[str] = None):
        self.positions = positions
        self.evaluations = evaluations
        self.moves = moves if moves else [None] * len(positions)
        
    def __len__(self):
        return len(self.positions)
    
    def __getitem__(self, idx):
        position_tensor = self._position_to_tensor(self.positions[idx])
        evaluation = torch.tensor(self.evaluations[idx], dtype=torch.float32)
        
        if self.moves[idx]:
            move_tensor = self._move_to_tensor(self.moves[idx], self.positions[idx])
            return position_tensor, evaluation, move_tensor
        
        return position_tensor, evaluation
    
    def _position_to_tensor(self, fen: str) -> torch.Tensor:
        """Convert FEN position to tensor representation"""
        board = chess.Board(fen)
        tensor = torch.zeros(8, 8, 12)  # 8x8 board, 12 piece types (6 per color)
        
        piece_to_idx = {
            chess.PAWN: 0, chess.ROOK: 1, chess.KNIGHT: 2,
            chess.BISHOP: 3, chess.QUEEN: 4, chess.KING: 5
        }
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                row, col = divmod(square, 8)
                piece_idx = piece_to_idx[piece.piece_type]
                if piece.color == chess.BLACK:
                    piece_idx += 6
                tensor[row, col, piece_idx] = 1.0
        
        return tensor
    
    def _move_to_tensor(self, move_uci: str, fen: str) -> torch.Tensor:
        """Convert UCI move to tensor representation"""
        board = chess.Board(fen)
        move = chess.Move.from_uci(move_uci)
        
        # Simple move encoding: from_square, to_square, promotion
        move_tensor = torch.zeros(4096)  # 64*64 possible moves
        
        from_square = move.from_square
        to_square = move.to_square
        move_idx = from_square * 64 + to_square
        
        move_tensor[move_idx] = 1.0
        
        return move_tensor

class PositionEvaluator(nn.Module):
    """Neural network for position evaluation"""
    
    def __init__(self, input_channels: int = 12):
        super(PositionEvaluator, self).__init__()
        
        # Convolutional layers for spatial features
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Residual blocks
        self.res_blocks = nn.ModuleList([
            ResidualBlock(128) for _ in range(4)
        ])
        
        # Global pooling and final layers
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1)
        
        self.dropout = nn.Dropout(0.3)
        self.batch_norm1 = nn.BatchNorm2d(32)
        self.batch_norm2 = nn.BatchNorm2d(64)
        self.batch_norm3 = nn.BatchNorm2d(128)
        
    def forward(self, x):
        # Convolutional layers
        x = F.relu(self.batch_norm1(self.conv1(x)))
        x = F.relu(self.batch_norm2(self.conv2(x)))
        x = F.relu(self.batch_norm3(self.conv3(x)))
        
        # Residual blocks
        for res_block in self.res_blocks:
            x = res_block(x)
        
        # Global pooling and fully connected layers
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.tanh(self.fc3(x))  # Output between -1 and 1
        
        return x

class ResidualBlock(nn.Module):
    """Residual block for deeper networks"""
    
    def __init__(self, channels: int):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.batch_norm1 = nn.BatchNorm2d(channels)
        self.batch_norm2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        x = F.relu(self.batch_norm1(self.conv1(x)))
        x = self.batch_norm2(self.conv2(x))
        x += residual
        x = F.relu(x)
        return x

class MovePredictor(nn.Module):
    """Neural network for move prediction"""
    
    def __init__(self, input_channels: int = 12):
        super(MovePredictor, self).__init__()
        
        # Shared convolutional layers
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        
        # Move prediction head
        self.move_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 4096)  # 64*64 possible moves
        )
        
    def forward(self, x):
        features = self.conv_layers(x)
        move_logits = self.move_head(features)
        return F.softmax(move_logits, dim=1)

class TranspositionTable:
    """Transposition table for caching position evaluations"""
    
    def __init__(self, max_size: int = 1000000):
        self.table = {}
        self.max_size = max_size
        self.hits = 0
        self.misses = 0
        
    def get(self, position_hash: int, depth: int) -> Optional[Tuple[float, chess.Move, int]]:
        """Get cached evaluation if available"""
        key = (position_hash, depth)
        if key in self.table:
            self.hits += 1
            return self.table[key]
        self.misses += 1
        return None
    
    def store(self, position_hash: int, depth: int, evaluation: float, best_move: chess.Move, node_type: int):
        """Store evaluation in cache"""
        if len(self.table) >= self.max_size:
            # Remove oldest entries (simple FIFO)
            keys_to_remove = list(self.table.keys())[:self.max_size // 10]
            for key in keys_to_remove:
                del self.table[key]
        
        key = (position_hash, depth)
        self.table[key] = (evaluation, best_move, node_type)
    
    def clear(self):
        """Clear the transposition table"""
        self.table.clear()
        self.hits = 0
        self.misses = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0
        
        return {
            'size': len(self.table),
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'max_size': self.max_size
        }

class ChessEvaluator:
    """Traditional chess position evaluator with heuristics"""
    
    def __init__(self):
        # Piece values
        self.piece_values = {
            chess.PAWN: 100,
            chess.KNIGHT: 320,
            chess.BISHOP: 330,
            chess.ROOK: 500,
            chess.QUEEN: 900,
            chess.KING: 20000
        }
        
        # Piece-square tables for positional evaluation
        self.pawn_table = [
            [0,  0,  0,  0,  0,  0,  0,  0],
            [50, 50, 50, 50, 50, 50, 50, 50],
            [10, 10, 20, 30, 30, 20, 10, 10],
            [5,  5, 10, 25, 25, 10,  5,  5],
            [0,  0,  0, 20, 20,  0,  0,  0],
            [5, -5,-10,  0,  0,-10, -5,  5],
            [5, 10, 10,-20,-20, 10, 10,  5],
            [0,  0,  0,  0,  0,  0,  0,  0]
        ]
        
        self.knight_table = [
            [-50,-40,-30,-30,-30,-30,-40,-50],
            [-40,-20,  0,  0,  0,  0,-20,-40],
            [-30,  0, 10, 15, 15, 10,  0,-30],
            [-30,  5, 15, 20, 20, 15,  5,-30],
            [-30,  0, 15, 20, 20, 15,  0,-30],
            [-30,  5, 10, 15, 15, 10,  5,-30],
            [-40,-20,  0,  5,  5,  0,-20,-40],
            [-50,-40,-30,-30,-30,-30,-40,-50]
        ]
        
    def evaluate_position(self, board: chess.Board) -> float:
        """Evaluate chess position using traditional heuristics"""
        if board.is_checkmate():
            return -20000 if board.turn else 20000
        
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        
        score = 0
        
        # Material evaluation
        score += self._evaluate_material(board)
        
        # Positional evaluation
        score += self._evaluate_position_tables(board)
        
        # King safety
        score += self._evaluate_king_safety(board)
        
        # Pawn structure
        score += self._evaluate_pawn_structure(board)
        
        # Piece mobility
        score += self._evaluate_mobility(board)
        
        return score if board.turn == chess.WHITE else -score
    
    def _evaluate_material(self, board: chess.Board) -> float:
        """Evaluate material balance"""
        score = 0
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                value = self.piece_values[piece.piece_type]
                score += value if piece.color == chess.WHITE else -value
        
        return score
    
    def _evaluate_position_tables(self, board: chess.Board) -> float:
        """Evaluate piece positions using piece-square tables"""
        score = 0
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                row, col = divmod(square, 8)
                
                if piece.piece_type == chess.PAWN:
                    table_score = self.pawn_table[row][col]
                elif piece.piece_type == chess.KNIGHT:
                    table_score = self.knight_table[row][col]
                else:
                    table_score = 0
                
                if piece.color == chess.WHITE:
                    score += table_score
                else:
                    score -= table_score
        
        return score
    
    def _evaluate_king_safety(self, board: chess.Board) -> float:
        """Evaluate king safety"""
        score = 0
        
        for color in [chess.WHITE, chess.BLACK]:
            king_square = board.king(color)
            if king_square is None:
                continue
                
            # Penalty for exposed king
            attackers = len(board.attackers(not color, king_square))
            king_safety_score = -attackers * 50
            
            score += king_safety_score if color == chess.WHITE else -king_safety_score
        
        return score
    
    def _evaluate_pawn_structure(self, board: chess.Board) -> float:
        """Evaluate pawn structure"""
        score = 0
        
        # Count doubled, isolated, and passed pawns
        for color in [chess.WHITE, chess.BLACK]:
            pawns = board.pieces(chess.PAWN, color)
            
            # Doubled pawns penalty
            files = defaultdict(int)
            for pawn_square in pawns:
                file = chess.square_file(pawn_square)
                files[file] += 1
            
            doubled_penalty = sum(max(0, count - 1) * 50 for count in files.values())
            score += -doubled_penalty if color == chess.WHITE else doubled_penalty
        
        return score
    
    def _evaluate_mobility(self, board: chess.Board) -> float:
        """Evaluate piece mobility"""
        score = 0
        
        # Count legal moves for each side
        white_mobility = len(list(board.legal_moves)) if board.turn == chess.WHITE else 0
        
        board.push(chess.Move.null())  # Switch turns
        black_mobility = len(list(board.legal_moves)) if board.turn == chess.BLACK else 0
        board.pop()
        
        score += (white_mobility - black_mobility) * 10
        
        return score
    
    def get_game_phase(self, board: chess.Board) -> GamePhase:
        """Determine game phase based on material"""
        total_material = 0
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece and piece.piece_type != chess.KING:
                total_material += self.piece_values.get(piece.piece_type, 0)
        
        if total_material > 6000:
            return GamePhase.OPENING
        elif total_material > 2000:
            return GamePhase.MIDDLEGAME
        else:
            return GamePhase.ENDGAME

class AlphaBetaSearch:
    """Alpha-beta minimax search algorithm"""
    
    def __init__(self, evaluator: ChessEvaluator, transposition_table: TranspositionTable):
        self.evaluator = evaluator
        self.tt = transposition_table
        self.nodes_evaluated = 0
        self.max_depth = 6
        
    def search(self, board: chess.Board, depth: int, alpha: float = -float('inf'), 
               beta: float = float('inf'), maximizing: bool = True) -> Tuple[float, Optional[chess.Move]]:
        """Alpha-beta search with transposition table"""
        self.nodes_evaluated += 1
        
        # Check transposition table
        position_hash = chess.polyglot.zobrist_hash(board)
        tt_entry = self.tt.get(position_hash, depth)
        
        if tt_entry:
            evaluation, best_move, node_type = tt_entry
            return evaluation, best_move
        
        # Base case
        if depth == 0 or board.is_game_over():
            evaluation = self.evaluator.evaluate_position(board)
            return evaluation, None
        
        best_move = None
        
        if maximizing:
            max_eval = -float('inf')
            
            for move in self._order_moves(board):
                board.push(move)
                evaluation, _ = self.search(board, depth - 1, alpha, beta, False)
                board.pop()
                
                if evaluation > max_eval:
                    max_eval = evaluation
                    best_move = move
                
                alpha = max(alpha, evaluation)
                if beta <= alpha:
                    break  # Alpha-beta pruning
            
            # Store in transposition table
            self.tt.store(position_hash, depth, max_eval, best_move, 1)
            return max_eval, best_move
            
        else:
            min_eval = float('inf')
            
            for move in self._order_moves(board):
                board.push(move)
                evaluation, _ = self.search(board, depth - 1, alpha, beta, True)
                board.pop()
                
                if evaluation < min_eval:
                    min_eval = evaluation
                    best_move = move
                
                beta = min(beta, evaluation)
                if beta <= alpha:
                    break  # Alpha-beta pruning
            
            # Store in transposition table
            self.tt.store(position_hash, depth, min_eval, best_move, -1)
            return min_eval, best_move
    
    def _order_moves(self, board: chess.Board) -> List[chess.Move]:
        """Order moves for better alpha-beta pruning"""
        moves = list(board.legal_moves)
        
        # Simple move ordering: captures first, then other moves
        def move_priority(move):
            priority = 0
            
            # Captures
            if board.is_capture(move):
                captured_piece = board.piece_at(move.to_square)
                if captured_piece:
                    priority += self.evaluator.piece_values.get(captured_piece.piece_type, 0)
            
            # Checks
            board.push(move)
            if board.is_check():
                priority += 100
            board.pop()
            
            # Promotions
            if move.promotion:
                priority += 800
            
            return priority
        
        moves.sort(key=move_priority, reverse=True)
        return moves

class OpeningBook:
    """Opening book for chess moves"""
    
    def __init__(self):
        self.book = {}
        self.load_opening_book()
    
    def load_opening_book(self):
        """Load opening book with common openings"""
        # Simplified opening book - in practice, load from ECO database
        openings = {
            # Italian Game
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1": ["e7e5"],
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2": ["g1f3"],
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2": ["b8c6"],
            
            # Ruy Lopez
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3": ["f1b5"],
            
            # Sicilian Defense
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1": ["c7c5"],
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2": ["g1f3"],
        }
        
        for fen, moves in openings.items():
            self.book[fen] = moves
    
    def get_book_move(self, board: chess.Board) -> Optional[chess.Move]:
        """Get opening book move if available"""
        fen = board.fen().split(' ')[0] + ' ' + ('w' if board.turn else 'b') + ' ' + \
              board.fen().split(' ')[2] + ' ' + board.fen().split(' ')[3] + ' 0 1'
        
        if fen in self.book:
            move_uci = random.choice(self.book[fen])
            try:
                move = chess.Move.from_uci(move_uci)
                if move in board.legal_moves:
                    return move
            except:
                pass
        
        return None

class GameDatabase:
    """Database for storing and analyzing chess games"""
    
    def __init__(self, db_path: str = 'chess_games.db'):
        self.db_path = db_path
        self.connection = sqlite3.connect(db_path)
        self.create_tables()
    
    def create_tables(self):
        """Create database tables"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS games (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                white_player TEXT,
                black_player TEXT,
                result TEXT,
                opening TEXT,
                moves TEXT,
                evaluation TEXT,
                game_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                time_control TEXT,
                elo_white INTEGER,
                elo_black INTEGER
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id INTEGER,
                move_number INTEGER,
                fen TEXT,
                evaluation REAL,
                best_move TEXT,
                depth INTEGER,
                FOREIGN KEY (game_id) REFERENCES games (id)
            )
        ''')
        
        self.connection.commit()
    
    def save_game(self, game_data: Dict[str, Any]) -> int:
        """Save game to database"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT INTO games (white_player, black_player, result, opening, moves, 
                             evaluation, time_control, elo_white, elo_black)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            game_data.get('white_player', 'Unknown'),
            game_data.get('black_player', 'Unknown'),
            game_data.get('result', '*'),
            game_data.get('opening', 'Unknown'),
            game_data.get('moves', ''),
            json.dumps(game_data.get('evaluation', [])),
            game_data.get('time_control', 'Unknown'),
            game_data.get('elo_white', 0),
            game_data.get('elo_black', 0)
        ))
        
        game_id = cursor.lastrowid
        self.connection.commit()
        
        return game_id
    
    def save_position(self, game_id: int, move_number: int, fen: str, 
                     evaluation: float, best_move: str, depth: int):
        """Save position analysis"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT INTO positions (game_id, move_number, fen, evaluation, best_move, depth)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (game_id, move_number, fen, evaluation, best_move, depth))
        
        self.connection.commit()
    
    def get_games_by_opening(self, opening: str) -> List[Dict[str, Any]]:
        """Get games by opening"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            SELECT * FROM games WHERE opening LIKE ? ORDER BY game_date DESC
        ''', (f'%{opening}%',))
        
        games = []
        for row in cursor.fetchall():
            games.append({
                'id': row[0],
                'white_player': row[1],
                'black_player': row[2],
                'result': row[3],
                'opening': row[4],
                'moves': row[5],
                'game_date': row[7]
            })
        
        return games
    
    def analyze_player_performance(self, player_name: str) -> Dict[str, Any]:
        """Analyze player performance statistics"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            SELECT result, COUNT(*) FROM games 
            WHERE white_player = ? OR black_player = ?
            GROUP BY result
        ''', (player_name, player_name))
        
        results = dict(cursor.fetchall())
        
        total_games = sum(results.values())
        wins = results.get('1-0', 0) + results.get('0-1', 0)
        draws = results.get('1/2-1/2', 0)
        
        return {
            'total_games': total_games,
            'wins': wins,
            'draws': draws,
            'losses': total_games - wins - draws,
            'win_rate': wins / total_games if total_games > 0 else 0,
            'draw_rate': draws / total_games if total_games > 0 else 0
        }

class ChessEngine:
    """Main chess engine integrating all components"""
    
    def __init__(self, use_neural_network: bool = True):
        self.evaluator = ChessEvaluator()
        self.transposition_table = TranspositionTable()
        self.search = AlphaBetaSearch(self.evaluator, self.transposition_table)
        self.opening_book = OpeningBook()
        self.database = GameDatabase()
        
        # Neural network components
        self.use_neural_network = use_neural_network
        if use_neural_network:
            self.position_evaluator = PositionEvaluator()
            self.move_predictor = MovePredictor()
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.position_evaluator.to(self.device)
            self.move_predictor.to(self.device)
        
        self.search_depth = 6
        self.time_limit = 5.0  # seconds
        
        logger.info(f"Chess engine initialized (Neural Network: {use_neural_network})")
    
    def get_best_move(self, board: chess.Board) -> MoveEvaluation:
        """Get the best move for current position"""
        start_time = time.time()
        
        # Check opening book first
        book_move = self.opening_book.get_book_move(board)
        if book_move:
            return MoveEvaluation(
                move=book_move,
                score=0.0,
                depth=0,
                principal_variation=[book_move],
                evaluation_time=time.time() - start_time,
                nodes_evaluated=1
            )
        
        # Use neural network if available and trained
        if self.use_neural_network and hasattr(self, 'trained_position_evaluator'):
            neural_move = self._get_neural_network_move(board)
            if neural_move:
                return neural_move
        
        # Use traditional search
        self.search.nodes_evaluated = 0
        evaluation, best_move = self.search.search(
            board, 
            self.search_depth, 
            maximizing=board.turn == chess.WHITE
        )
        
        if best_move is None and board.legal_moves:
            best_move = random.choice(list(board.legal_moves))
            evaluation = self.evaluator.evaluate_position(board)
        
        return MoveEvaluation(
            move=best_move,
            score=evaluation,
            depth=self.search_depth,
            principal_variation=[best_move] if best_move else [],
            evaluation_time=time.time() - start_time,
            nodes_evaluated=self.search.nodes_evaluated
        )
    
    def _get_neural_network_move(self, board: chess.Board) -> Optional[MoveEvaluation]:
        """Get move using neural network"""
        try:
            # Convert position to tensor
            dataset = ChessDataset([board.fen()], [0.0])
            position_tensor = dataset[0][0].unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # Get position evaluation
                position_eval = self.position_evaluator(position_tensor).item()
                
                # Get move probabilities
                move_probs = self.move_predictor(position_tensor).cpu().numpy()[0]
                
                # Convert to legal moves
                legal_moves = list(board.legal_moves)
                if not legal_moves:
                    return None
                
                # Find best legal move
                best_move = None
                best_prob = -1
                
                for move in legal_moves:
                    move_idx = move.from_square * 64 + move.to_square
                    if move_idx < len(move_probs) and move_probs[move_idx] > best_prob:
                        best_prob = move_probs[move_idx]
                        best_move = move
                
                if best_move:
                    return MoveEvaluation(
                        move=best_move,
                        score=position_eval,
                        depth=1,
                        principal_variation=[best_move],
                        evaluation_time=0.1,
                        nodes_evaluated=1
                    )
        
        except Exception as e:
            logger.warning(f"Neural network move prediction failed: {e}")
        
        return None
    
    def analyze_position(self, board: chess.Board) -> PositionAnalysis:
        """Comprehensive position analysis"""
        evaluation = self.evaluator.evaluate_position(board)
        game_phase = self.evaluator.get_game_phase(board)
        
        # Get best move
        move_eval = self.get_best_move(board)
        
        # Analyze king safety
        king_safety = {}
        for color in [chess.WHITE, chess.BLACK]:
            king_square = board.king(color)
            if king_square:
                attackers = len(board.attackers(not color, king_square))
                king_safety[color] = -attackers * 0.5
        
        # Analyze pawn structure
        pawn_structure = self._analyze_pawn_structure(board)
        
        # Analyze piece activity
        piece_activity = self._analyze_piece_activity(board)
        
        # Detect tactical motifs
        tactical_motifs = self._detect_tactical_motifs(board)
        
        return PositionAnalysis(
            fen=board.fen(),
            evaluation=evaluation,
            best_move=move_eval.move,
            game_phase=game_phase,
            material_balance=self._calculate_material_balance(board),
            king_safety=king_safety,
            pawn_structure=pawn_structure,
            piece_activity=piece_activity,
            tactical_motifs=tactical_motifs
        )
    
    def _analyze_pawn_structure(self, board: chess.Board) -> Dict[str, float]:
        """Analyze pawn structure features"""
        structure = {
            'doubled_pawns': 0,
            'isolated_pawns': 0,
            'passed_pawns': 0,
            'pawn_islands': 0
        }
        
        for color in [chess.WHITE, chess.BLACK]:
            pawns = board.pieces(chess.PAWN, color)
            
            # Count pawns per file
            files = defaultdict(int)
            for pawn_square in pawns:
                file = chess.square_file(pawn_square)
                files[file] += 1
            
            # Doubled pawns
            structure['doubled_pawns'] += sum(max(0, count - 1) for count in files.values())
            
            # Pawn islands
            occupied_files = sorted(files.keys())
            islands = 1 if occupied_files else 0
            for i in range(1, len(occupied_files)):
                if occupied_files[i] - occupied_files[i-1] > 1:
                    islands += 1
            structure['pawn_islands'] += islands
        
        return structure
    
    def _analyze_piece_activity(self, board: chess.Board) -> Dict[str, float]:
        """Analyze piece activity and mobility"""
        activity = {
            'total_mobility': len(list(board.legal_moves)),
            'piece_development': 0,
            'central_control': 0
        }
        
        # Count developed pieces (not on starting squares)
        starting_squares = {
            chess.WHITE: [chess.B1, chess.C1, chess.D1, chess.F1, chess.G1],
            chess.BLACK: [chess.B8, chess.C8, chess.D8, chess.F8, chess.G8]
        }
        
        for color in [chess.WHITE, chess.BLACK]:
            developed = 0
            for piece_type in [chess.KNIGHT, chess.BISHOP, chess.QUEEN]:
                pieces = board.pieces(piece_type, color)
                for square in pieces:
                    if square not in starting_squares[color]:
                        developed += 1
            activity['piece_development'] += developed
        
        # Central control (e4, e5, d4, d5)
        central_squares = [chess.E4, chess.E5, chess.D4, chess.D5]
        for square in central_squares:
            if board.piece_at(square):
                activity['central_control'] += 1
        
        return activity
    
    def _detect_tactical_motifs(self, board: chess.Board) -> List[str]:
        """Detect common tactical motifs"""
        motifs = []
        
        # Check for checks
        if board.is_check():
            motifs.append("check")
        
        # Look for captures
        for move in board.legal_moves:
            if board.is_capture(move):
                motifs.append("capture_available")
                break
        
        # Look for promotions
        for move in board.legal_moves:
            if move.promotion:
                motifs.append("promotion_available")
                break
        
        # Simple pin detection
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece and piece.piece_type in [chess.BISHOP, chess.ROOK, chess.QUEEN]:
                # Check if piece is pinning something
                for target_square in board.attacks(square):
                    if board.piece_at(target_square):
                        motifs.append("pin_detected")
                        break
        
        return list(set(motifs))  # Remove duplicates
    
    def _calculate_material_balance(self, board: chess.Board) -> int:
        """Calculate material balance"""
        balance = 0
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                value = self.evaluator.piece_values.get(piece.piece_type, 0)
                balance += value if piece.color == chess.WHITE else -value
        
        return balance
    
    def train_neural_networks(self, training_data: List[Tuple[str, float, str]]):
        """Train neural networks on position data"""
        if not self.use_neural_network:
            logger.warning("Neural networks not enabled")
            return
        
        logger.info(f"Training neural networks on {len(training_data)} positions")
        
        # Prepare data
        positions, evaluations, moves = zip(*training_data)
        dataset = ChessDataset(list(positions), list(evaluations), list(moves))
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Train position evaluator
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.position_evaluator.parameters(), lr=0.001)
        
        self.position_evaluator.train()
        
        for epoch in range(10):
            total_loss = 0
            for batch in dataloader:
                if len(batch) == 3:
                    positions_batch, evaluations_batch, moves_batch = batch
                else:
                    positions_batch, evaluations_batch = batch
                
                positions_batch = positions_batch.to(self.device)
                evaluations_batch = evaluations_batch.to(self.device)
                
                optimizer.zero_grad()
                predictions = self.position_evaluator(positions_batch).squeeze()
                loss = criterion(predictions, evaluations_batch)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            logger.info(f"Epoch {epoch+1}/10, Loss: {total_loss/len(dataloader):.4f}")
        
        self.position_evaluator.eval()
        self.trained_position_evaluator = True
        logger.info("Neural network training completed")
    
    def play_game(self, opponent_engine=None, time_control: float = 5.0) -> Dict[str, Any]:
        """Play a complete game"""
        board = chess.Board()
        moves = []
        evaluations = []
        move_times = []
        
        game_start = time.time()
        
        while not board.is_game_over():
            move_start = time.time()
            
            if board.turn == chess.WHITE or opponent_engine is None:
                # Our engine's turn
                move_eval = self.get_best_move(board)
                move = move_eval.move
                evaluation = move_eval.score
            else:
                # Opponent's turn
                move_eval = opponent_engine.get_best_move(board)
                move = move_eval.move
                evaluation = -move_eval.score  # Flip evaluation
            
            if move is None:
                break
            
            move_time = time.time() - move_start
            
            moves.append(move.uci())
            evaluations.append(evaluation)
            move_times.append(move_time)
            
            board.push(move)
            
            # Log progress
            if len(moves) % 10 == 0:
                logger.info(f"Move {len(moves)}: {move.uci()}, Eval: {evaluation:.2f}")
        
        # Determine result
        result = "*"
        if board.is_checkmate():
            result = "1-0" if board.turn == chess.BLACK else "0-1"
        elif board.is_stalemate() or board.is_insufficient_material():
            result = "1/2-1/2"
        
        game_data = {
            'moves': ' '.join(moves),
            'result': result,
            'evaluations': evaluations,
            'move_times': move_times,
            'total_time': time.time() - game_start,
            'final_position': board.fen(),
            'total_moves': len(moves)
        }
        
        # Save game to database
        game_id = self.database.save_game({
            'white_player': 'ChessEngine',
            'black_player': 'Opponent' if opponent_engine else 'ChessEngine',
            'result': result,
            'moves': game_data['moves'],
            'evaluation': evaluations
        })
        
        game_data['game_id'] = game_id
        
        logger.info(f"Game completed: {result}, {len(moves)} moves, {game_data['total_time']:.2f}s")
        
        return game_data
    
    def get_engine_stats(self) -> Dict[str, Any]:
        """Get engine performance statistics"""
        tt_stats = self.transposition_table.get_stats()
        
        return {
            'search_depth': self.search_depth,
            'time_limit': self.time_limit,
            'neural_network_enabled': self.use_neural_network,
            'transposition_table': tt_stats,
            'opening_book_size': len(self.opening_book.book),
            'device': str(self.device) if hasattr(self, 'device') else 'CPU'
        }

# Utility functions and demonstration
def load_pgn_games(pgn_file: str, max_games: int = 1000) -> List[Tuple[str, float, str]]:
    """Load training data from PGN file"""
    training_data = []
    
    try:
        with open(pgn_file, 'r') as f:
            game_count = 0
            
            while game_count < max_games:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                
                board = game.board()
                
                for move in game.mainline_moves():
                    # Simple evaluation based on game result
                    result = game.headers.get('Result', '*')
                    if result == '1-0':
                        evaluation = 1.0 if board.turn == chess.WHITE else -1.0
                    elif result == '0-1':
                        evaluation = -1.0 if board.turn == chess.WHITE else 1.0
                    else:
                        evaluation = 0.0
                    
                    training_data.append((board.fen(), evaluation, move.uci()))
                    board.push(move)
                
                game_count += 1
                
                if game_count % 100 == 0:
                    logger.info(f"Loaded {game_count} games")
    
    except FileNotFoundError:
        logger.warning(f"PGN file {pgn_file} not found. Using synthetic data.")
        training_data = generate_synthetic_training_data(1000)
    
    return training_data

def generate_synthetic_training_data(num_positions: int) -> List[Tuple[str, float, str]]:
    """Generate synthetic training data"""
    training_data = []
    evaluator = ChessEvaluator()
    
    for _ in range(num_positions):
        board = chess.Board()
        
        # Play random moves to get diverse positions
        for _ in range(random.randint(5, 30)):
            if board.is_game_over():
                break
            
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break
            
            move = random.choice(legal_moves)
            board.push(move)
        
        if not board.is_game_over() and board.legal_moves:
            evaluation = evaluator.evaluate_position(board) / 1000.0  # Normalize
            best_move = random.choice(list(board.legal_moves))
            training_data.append((board.fen(), evaluation, best_move.uci()))
    
    return training_data

def demonstrate_chess_engine():
    """Demonstrate chess engine capabilities"""
    print("=== Chess Engine Demonstration ===\n")
    
    # Initialize engine
    engine = ChessEngine(use_neural_network=True)
    
    # Create test position
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    
    print(f"Test Position: {board.fen()}")
    print(f"Board:\n{board}\n")
    
    # Get best move
    move_eval = engine.get_best_move(board)
    print("=== Move Evaluation ===")
    print(f"Best Move: {move_eval.move}")
    print(f"Evaluation: {move_eval.score:.2f}")
    print(f"Depth: {move_eval.depth}")
    print(f"Time: {move_eval.evaluation_time:.3f}s")
    print(f"Nodes: {move_eval.nodes_evaluated}\n")
    
    # Analyze position
    analysis = engine.analyze_position(board)
    print("=== Position Analysis ===")
    print(f"Game Phase: {analysis.game_phase.value}")
    print(f"Material Balance: {analysis.material_balance}")
    print(f"King Safety: {analysis.king_safety}")
    print(f"Tactical Motifs: {analysis.tactical_motifs}\n")
    
    # Generate training data and train neural networks
    print("=== Training Neural Networks ===")
    training_data = generate_synthetic_training_data(500)
    engine.train_neural_networks(training_data)
    
    # Play a short game
    print("\n=== Playing Sample Game ===")
    game_result = engine.play_game()
    print(f"Game Result: {game_result['result']}")
    print(f"Total Moves: {game_result['total_moves']}")
    print(f"Game Time: {game_result['total_time']:.2f}s")
    
    # Engine statistics
    stats = engine.get_engine_stats()
    print("\n=== Engine Statistics ===")
    print(json.dumps(stats, indent=2, default=str))

if __name__ == "__main__":
    demonstrate_chess_engine()
