import numpy as np
import matplotlib.pyplot as plt
import argparse

class PLA:
    def __init__(self, type):
        if type == 'PLA':
            data = np.loadtxt("data_PLA.dat")
            self.type = 'PLA'
        elif type == 'Pocket':
            data = np.loadtxt("data_Pocket.dat")
            self.type = 'Pocket'
        
        X, Y = data[:,:2], np.array(data[:,2], dtype='int')
        self.N = len(data)
        self.Y = Y
        # Replace ? by a new X, which expanding X with one more column of ones. 
        self.X = np.concatenate([np.ones((self.N, 1)), X], axis=1)
        

    def solve_PLA(self):
        # Your code goes here:
        w = np.zeros(self.X.shape[1])

        while self.check(w) > 0:
            margins = self.Y * (self.X @ w)
            mis_idx = np.where(margins <= 0)[0]

            if mis_idx.size == 0:
                break

            i = np.random.choice(mis_idx)
            w = w + self.Y[i] * self.X[i]

        return w


    def solve_Pocket(self):
        # Your code goes here:
        w = np.zeros(self.X.shape[1])
        best_w = w.copy()
        best_err = self.check(w)

        for _ in range(50_000): # T is 50,000
            if best_err == 0:
                break

            margins = self.Y * (self.X @ w)
            mis_idx = np.where(margins <= 0)[0]

            if mis_idx.size == 0:
                best_w = w.copy()
                break

            i = np.random.choice(mis_idx)
            w = w + self.Y[i] * self.X[i]

            cur_err = self.check(w)
            if cur_err < best_err:
                best_err = cur_err
                best_w = w.copy()

        return best_w

    def check(self, w):
        # check number of mistakes of given w on all points 
        margins = self.Y * (self.X @ w)
        return int(np.sum(margins <= 0))

    def plot(self, w, points_only = False):
        for i in range(self.N):
            if self.Y[i] == 1:
                plt.plot(self.X[i,1], self.X[i,2], 'ro')
            else:
                plt.plot(self.X[i,1], self.X[i,2], 'b*')
        if not points_only:
            x = np.arange(0,1.01,0.1)
            y = -(w[0] + w[1] * x)/w[2]
            plt.plot(x,y,'k')
        plt.xticks([], [])
        plt.yticks([], [])
        plt.xlim(0,1)
        plt.ylim(0,1)
        plt.savefig(self.type + ".png")
        plt.show()

'''if __name__ == "__main__":
    # Run PLA 
    obj = PLA(type = 'PLA')
    w = obj.solve_PLA()
    obj.plot(w)

    # Run Pocket
    obj = PLA(type = 'Pocket')
    w = obj.solve_Pocket()
    obj.plot(w)'''

# use an AI to convert the previous main statement to use terminal parameters
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", choices=["PLA","Pocket"], required=True)
    args = parser.parse_args()

    obj = PLA(type=args.type)
    if args.type == "PLA":
        w = obj.solve_PLA()
    else:
        w = obj.solve_Pocket()

    obj.plot(w)
