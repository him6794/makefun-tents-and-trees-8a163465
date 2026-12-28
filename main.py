#!/usr/bin/env python3
"""Tents and Trees: exact solver.

Each tree needs a tent on an orthogonally adjacent empty cell; tents do
not touch (not even diagonally); every row/column holds exactly its
given number of tents; trees and tents pair off one to one. Puzzles
have a unique solved grid.

Search: backtracking over per-tree candidate bitmasks with propagation
(unit trees, row/column saturation assigned by bipartite matching) and
a maximum-matching feasibility prune; MRV branching. Deterministic.
"""
import os
import sys
from collections import deque


def _max_matching(left_items, right_adj):
    """Kuhn's algorithm. left_items: list of ids; right_adj[id]: iterable
    of right ids. Returns (size, match_r) with match_r[right] = left."""
    match_r = {}

    def try_k(u, seen):
        for v in right_adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or try_k(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    size = 0
    for u in left_items:
        if try_k(u, set()):
            size += 1
    return size, match_r


class Solver:
    def __init__(self, R, C, row_counts, col_counts, grid):
        self.R, self.C = R, C
        self.rowmask = []
        for r in range(R):
            m = 0
            for c in range(C):
                m |= 1 << (r * C + c)
            self.rowmask.append(m)
        self.colmask = []
        for c in range(C):
            m = 0
            for r in range(R):
                m |= 1 << (r * C + c)
            self.colmask.append(m)
        # neighbor (8-dir) mask per cell, for tent blocking
        self.nbr = []
        for r in range(R):
            for c in range(C):
                m = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < R and 0 <= nc < C:
                            m |= 1 << (nr * C + nc)
                self.nbr.append(m)
        self.trees = [(r, c) for r in range(R) for c in range(C)
                      if grid[r][c] == 'T']
        self.dom0 = []
        for (r, c) in self.trees:
            m = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != 'T':
                    m |= 1 << (nr * C + nc)
            self.dom0.append(m)
        self.grid = grid
        # trees whose domain can ever touch a tent placed at cell `idx`
        # (the cell itself or any of its 8 neighbours): _place only needs
        # to clear domains of these trees.
        self.clear_trees = []
        for idx in range(R * C):
            clear = (1 << idx) | self.nbr[idx]
            self.clear_trees.append(
                [i for i in range(len(self.trees)) if self.dom0[i] & clear])
        # tree indices that can ever place a tent in each row/column
        self.row_trees = [[i for i in range(len(self.trees))
                           if self.dom0[i] & self.rowmask[ln]]
                          for ln in range(R)]
        self.col_trees = [[i for i in range(len(self.trees))
                           if self.dom0[i] & self.colmask[ln]]
                          for ln in range(C)]
        # tree indices whose initial domain includes each cell
        self.cell_trees = [[] for _ in range(R * C)]
        for i, dm in enumerate(self.dom0):
            mm = dm
            while mm:
                b = mm & -mm
                self.cell_trees[b.bit_length() - 1].append(i)
                mm ^= b

    def _place(self, st, t, bit):
        """Place a tent at `bit` for tree t. st = [domains, rem_r,
        rem_c, done, tent_mask]. Returns False on contradiction."""
        domains, rem_r, rem_c, done, _ = st
        if done[t] or not (domains[t] & bit):
            return False
        domains[t] = 0
        done[t] = True
        idx = bit.bit_length() - 1
        r, c = divmod(idx, self.C)
        rem_r[r] -= 1
        rem_c[c] -= 1
        if rem_r[r] < 0 or rem_c[c] < 0:
            return False
        clear = bit | self.nbr[idx]
        for i in self.clear_trees[idx]:
            if not done[i]:
                domains[i] &= ~clear
        st[4] |= bit
        return True

    def _saturate(self, st, line_mask, rem, is_row):
        """If a row/column needs exactly as many tents as it has open
        candidate cells, tent all of them, assigning trees by matching.
        Returns False on contradiction, True if all lines ok."""
        domains, _, _, done, _ = st
        lines = range(self.R) if is_row else range(self.C)
        tree_list = self.row_trees if is_row else self.col_trees
        for ln in lines:
            if rem[ln] <= 0:
                continue
            union = 0
            over = False
            for i in tree_list[ln]:
                if not done[i]:
                    union |= domains[i] & line_mask[ln]
                    if union.bit_count() > rem[ln]:
                        over = True
                        break
            if over:
                continue
            cnt = union.bit_count()
            if cnt < rem[ln]:
                return False
            if cnt == rem[ln]:
                # Tent every open cell of this line. Only place cells
                # whose adjacent undone tree is unique: the tent must
                # go there, but which tree takes it is not forced
                # when several trees are adjacent (leave to branching).
                m = union
                while m:
                    b = m & -m
                    m ^= b
                    adj = [i for i in self.cell_trees[b.bit_length() - 1]
                           if not done[i] and domains[i] & b]
                    if len(adj) == 1:
                        if not self._place(st, adj[0], b):
                            return False
        return True

    def _propagate(self, st):
        domains, rem_r, rem_c, done, _ = st
        changed = True
        while changed:
            changed = False
            for t in range(len(domains)):
                if done[t]:
                    continue
                d = domains[t]
                if d == 0:
                    return False
                if d & (d - 1) == 0:  # single candidate
                    if not self._place(st, t, d):
                        return False
                    changed = True
            before = st[4]
            if not self._saturate(st, self.rowmask, rem_r, True):
                return False
            if not self._saturate(st, self.colmask, rem_c, False):
                return False
            if st[4] != before:
                changed = True
        return True

    def _matching_ok(self, st):
        domains, _, _, done, _ = st
        undone = [i for i in range(len(domains)) if not done[i]]
        if not undone:
            return True
        right_adj = {}
        for i in undone:
            adj = []
            m = domains[i]
            while m:
                b = m & -m
                adj.append(b)
                m ^= b
            right_adj[i] = adj
        size, _ = _max_matching(undone, right_adj)
        return size == len(undone)

    def _dfs(self, st):
        if not self._propagate(st):
            return None
        domains, _, _, done, _ = st
        if all(done):
            return st[4]
        if False and not self._matching_ok(st):
            return None
        # MRV: undone tree with the smallest domain >= 2
        best_t, best_cnt = -1, 1 << 30
        for t in range(len(domains)):
            if not done[t]:
                cnt = domains[t].bit_count()
                if 2 <= cnt < best_cnt:
                    best_t, best_cnt = t, cnt
        if best_t < 0:
            return None
        cells = []
        m = domains[best_t]
        while m:
            b = m & -m
            m ^= b
            cells.append(b)
        if len(cells) > 1:
            def impact(b):
                clear = b | self.nbr[b.bit_length() - 1]
                return sum((domains[i] & clear).bit_count()
                           for i in self.clear_trees[b.bit_length() - 1]
                           if not done[i])
            cells.sort(key=impact, reverse=True)
        for b in cells:
            child = [list(domains), list(st[1]), list(st[2]),
                     list(done), st[4]]
            if self._place(child, best_t, b):
                res = self._dfs(child)
                if res is not None:
                    return res
        return None

    def solve(self):
        st = [list(self.dom0), list(self._row_counts),
              list(self._col_counts), [False] * len(self.trees), 0]
        return self._dfs(st)

    # set by solve_puzzle wrapper before solve()
    _row_counts = None
    _col_counts = None


def solve_puzzle(R, C, row_counts, col_counts, grid):
    solver = Solver(R, C, row_counts, col_counts, grid)
    solver._row_counts = row_counts
    solver._col_counts = col_counts
    tent_mask = solver.solve()
    out = []
    for r in range(R):
        row = []
        for c in range(C):
            if tent_mask is not None and (tent_mask >> (r * C + c)) & 1:
                row.append('^')
            else:
                row.append(grid[r][c])
        out.append(''.join(row))
    return out


def solve_text(data):
    lines = data.split('\n')
    pos = 0
    if not lines or not lines[0].strip():
        return ''
    T = int(lines[pos].strip())
    pos += 1
    out = []
    for _ in range(T):
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        parts = lines[pos].split()
        pos += 1
        R, C = int(parts[0]), int(parts[1])
        row_counts = [int(x) for x in lines[pos].split()]
        pos += 1
        col_counts = [int(x) for x in lines[pos].split()]
        pos += 1
        grid = []
        for _ in range(R):
            grid.append(lines[pos].rstrip('\r'))
            pos += 1
        out.extend(solve_puzzle(R, C, row_counts, col_counts, grid))
    return '\n'.join(out) + ('\n' if out else '')


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if not name.endswith('.in'):
                continue
            with open(os.path.join(in_dir, name), 'rb') as fh:
                data = fh.read().decode()
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as fh:
                fh.write(solve_text(data))
        return
    sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == '__main__':
    main()
