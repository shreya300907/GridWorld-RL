import numpy as np

class GridWorld:

    def __init__(self):

        self.rows = 6
        self.cols = 6

        self.goal = (5,5)
        self.start = (0,0)

        self.obstacles = [
            (1, 1),
            (1, 3),
            (2, 3),
            (3, 1),
            (4, 3)
        ]

        self.agent_pos = self.start

        self.actions = {
            0 : (-1,0),
            1 : (1,0),
            2 : (0,-1),
            3 : (0,1)
        }

    def reset(self):

        self.agent_pos = self.start
        return self.agent_pos

    def step(self, action):

        dr, dc = self.actions[action]

        r, c = self.agent_pos
        new_r = r + dr
        new_c = c + dc

        if (new_r < 0 or new_r >= self.rows or new_c < 0 or new_c >= self.cols):
            return -5, self.agent_pos, False

        if (new_r, new_c) in self.obstacles:
            return -5, self.agent_pos, False

        self.agent_pos = (new_r, new_c)

        if (self.agent_pos == self.goal):
            return 100, self.agent_pos, True

        return -1, self.agent_pos, False

    def display(self):

        grid = np.full((self.rows,self.cols),".")

        for (r,c) in self.obstacles:
            grid[r][c] = "#"

        sr, sc = self.start
        gr, gc = self.goal
        ar, ac = self.agent_pos

        grid[sr][sc] = "S"
        grid[gr][gc] = "G"
        grid[ar][ac] = "A"

        print(grid)