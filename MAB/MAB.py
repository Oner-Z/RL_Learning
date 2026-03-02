import numpy as np
import matplotlib.pyplot as plt

class MAB:
    def __init__(self, k):
        self.probs = np.random.uniform(size = k)  # Random probabilities for each arm
        self.best_index = np.argmax(self.probs)  # Index of the best arm
        self.max_prob = self.probs[self.best_index]  # Maximum probability
        self.k = k
    def step(self, k):
        if np.random.rand() < self.probs[k]:  # Simulate pulling the arm
            return 1  # Reward of 1 for success
        else:
            return 0  # Reward of 0 for failure
np.random.seed(42)  # Set seed for reproducibility
k = 10
mab = MAB(k)

class Solver:
    def __init__(self, bandit):
        self.bandit = bandit
        self.counts = np.zeros(bandit.k)  # Count of pulls for each arm
        self.regret = 0
        self.actions = []
        self.regrets = []
    def update_regret(self, action):
        self.regret += self.bandit.max_prob - self.bandit.probs[action]  # Update regret
        self.regrets.append(self.regret)  # Store regret history
    def select_action(self):
        raise NotImplementedError
    def run(self, n):
        for _ in range(n):
            k = self.select_action()  # Select an action
            self.counts[k] += 1  # Update count for the selected arm
            self.actions.append(k)  # Store the action taken
            self.update_regret(k)  # Update regret based on the action taken

class EpsilonGreedy(Solver):
    def __init__(self, bandit, epsilon = 0.1, init_prob = 1.0):
        super(EpsilonGreedy, self).__init__(bandit)
        self.epsilon = epsilon
        self.estimates = np.array([init_prob] * self.bandit.k)
    def select_action(self):
        if np.random.rand() < self.epsilon:  # Explore with probability epsilon
            k = np.random.randint(self.bandit.k)  # Randomly select an arm
        else:  # Exploit with probability 1 - epsilon
            k = np.argmax(self.estimates)  # Select the arm with the highest estimate
        r = self.bandit.step(k)  # Get reward from the selected arm
        self.estimates[k] += (r - self.estimates[k]) / (self.counts[k] + 1)  # Update the estimate for the selected arm
        return k
    
def plot_results(solvers, solver_names):
    """生成累积懊悔随时间变化的图像。输入solvers是一个列表,列表中的每个元素是一种特定的策略。
    而solver_names也是一个列表,存储每个策略的名称"""
    for idx, solver in enumerate(solvers):
        time_list = range(len(solver.regrets))
        plt.plot(time_list, solver.regrets, label=solver_names[idx])
    plt.xlabel('Time steps')
    plt.ylabel('Cumulative regrets')
    plt.title('%d-armed bandit' % solvers[0].bandit.k)
    plt.legend()
    plt.show()


np.random.seed(1)
epsilon_greedy_solver = EpsilonGreedy(mab, epsilon=0.01)
epsilon_greedy_solver.run(5000)
print('epsilon-贪婪算法的累积懊悔为：', epsilon_greedy_solver.regret)
plot_results([epsilon_greedy_solver], ["EpsilonGreedy"])